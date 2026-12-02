"""Jev client, answer caches and offline fakes.

Jev bills every call by input tokens, so identical questions about an identical use case are
answered once and replayed from a cache. Everything Jev returns is validated before the policy
sees it: a missing or malformed probability must surface as an upstream error, never as a silent
"no".
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import math
import os
import re
import tempfile
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Protocol, cast

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .settings import DEFAULT_JEV_INPUT_USD_PER_MILLION, Settings
from .types import BudgetExceeded, JevResult, Question, UpstreamError

logger = logging.getLogger("classifier.jev")

JEV_MODEL = "typesafe-ai/jev"
# Fakes price their pretend calls at list price without reading the environment.
DEFAULT_INPUT_USD_PER_MILLION = DEFAULT_JEV_INPUT_USD_PER_MILLION

UNAVAILABLE_RETRIES = 2
UNAVAILABLE_PAUSE_S = 2.0
RETRY_AFTER_DEFAULT_S = 30
RETRY_AFTER_MIN_S = 5
RETRY_AFTER_MAX_S = 3600
ESTIMATE_OVERHEAD_TOKENS = 1000

_KEY_RE = re.compile(r"[A-Za-z0-9_-]{1,128}")


# --------------------------------------------------------------------------- payload and keys


def _canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def request_payload(
    model: str, state: Mapping[str, object], questions: Sequence[Question]
) -> dict[str, object]:
    """The exact wire body. Duplicate ids would collapse silently on the wire, so they are rejected."""
    wire_questions: dict[str, object] = {}
    for question in questions:
        if question.id in wire_questions:
            raise ValueError(f"duplicate question id {question.id!r}")
        wire_questions[question.id] = {"type": "boolean", "instructions": question.instructions}
    return {
        "model": model,
        "state": dict(state),
        "questions": wire_questions,
        # Jev only, and the gateway must not let the provider train on use-case text.
        "providerOptions": {"gateway": {"disallowPromptTraining": True, "only": ["typesafe-ai"]}},
    }


def cache_key(payload: Mapping[str, object]) -> str:
    """Hash of the whole wire body, so a model, state or wording change never replays stale answers."""
    return _sha256(_canonical_json(payload))


def state_key(state: Mapping[str, object]) -> str:
    """Hash of the use case alone; recordings stay valid while question wording is tuned."""
    return _sha256(_canonical_json(state))


def estimate_input_tokens(state: Mapping[str, object], questions: Sequence[Question]) -> int:
    """Upper bound for budget checks: one token per UTF-8 byte of the body plus fixed overhead."""
    payload = request_payload(JEV_MODEL, state, questions)
    return len(json.dumps(payload, ensure_ascii=False).encode("utf-8")) + ESTIMATE_OVERHEAD_TOKENS


def _cost_usd(input_tokens: int, usd_per_million: float) -> float:
    return input_tokens * usd_per_million / 1e6


# --------------------------------------------------------------------------- caches


class JevCache(Protocol):
    def get(self, key: str) -> JevResult | None: ...

    def put(self, key: str, result: JevResult) -> None: ...


class MemoryCache:
    """Bounded LRU so a long-running process cannot grow without limit."""

    def __init__(self, max_items: int = 1000) -> None:
        if max_items < 1:
            raise ValueError("max_items must be at least 1")
        self._max_items = max_items
        self._items: OrderedDict[str, JevResult] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> JevResult | None:
        with self._lock:
            result = self._items.get(key)
            if result is not None:
                self._items.move_to_end(key)
            return result

    def put(self, key: str, result: JevResult) -> None:
        with self._lock:
            self._items[key] = result
            self._items.move_to_end(key)
            while len(self._items) > self._max_items:
                self._items.popitem(last=False)

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)


def _atomic_write_text(path: Path, text: str) -> None:
    """Readers never see a half-written file: write beside the target, then rename over it."""
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            tmp.unlink()
        raise


class FileCache:
    """One JSON file per key; survives restarts and makes eval reruns free."""

    def __init__(self, directory: Path) -> None:
        self._directory = directory
        directory.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        # Keys become file names, so anything that could escape the directory is refused.
        if not _KEY_RE.fullmatch(key):
            raise ValueError("cache key must be 1-128 characters of [A-Za-z0-9_-]")
        return self._directory / f"{key}.json"

    def get(self, key: str) -> JevResult | None:
        path = self._path(key)
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        try:
            return JevResult.model_validate_json(text)
        except ValidationError:
            logger.warning("jev_cache_corrupt file=%s; treating as a miss", path.name)
            return None

    def put(self, key: str, result: JevResult) -> None:
        _atomic_write_text(self._path(key), result.model_dump_json())


# --------------------------------------------------------------------------- HTTP client


def _probability(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        return None
    return number


def _normalise(answers: object, questions: Sequence[Question]) -> dict[str, float]:
    """Every requested id must come back as a boolean answer with a usable probability."""
    if not isinstance(answers, dict):
        raise UpstreamError("Jev returned no answers")
    by_id = cast("dict[str, object]", answers)
    probabilities: dict[str, float] = {}
    for question in questions:
        answer = by_id.get(question.id)
        if not isinstance(answer, dict):
            raise UpstreamError(f"Invalid Jev answer for {question.id}")
        fields = cast("dict[str, object]", answer)
        probability = _probability(fields.get("probability"))
        if fields.get("type") != "boolean" or probability is None:
            raise UpstreamError(f"Invalid Jev answer for {question.id}")
        probabilities[question.id] = probability
    return probabilities


def _retry_after_seconds(response: httpx.Response) -> int:
    try:
        seconds = int(response.headers.get("retry-after", str(RETRY_AFTER_DEFAULT_S)))
    except ValueError:
        seconds = RETRY_AFTER_DEFAULT_S
    return max(RETRY_AFTER_MIN_S, min(RETRY_AFTER_MAX_S, seconds))


def _usage_input_tokens(body: Mapping[str, object]) -> int | None:
    usage = body.get("usage")
    if not isinstance(usage, dict):
        return None
    tokens = cast("dict[str, object]", usage).get("inputTokens")
    if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0:
        return None
    return tokens


class HttpJevClient:
    """Calls Jev through the Vercel AI Gateway. The API key lives only inside `Settings` (SecretStr)."""

    def __init__(
        self,
        settings: Settings,
        *,
        cache: JevCache | None = None,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._settings = settings
        self._cache = cache
        self._transport = transport
        self._sleep = sleep
        self._monotonic = monotonic

    def __repr__(self) -> str:
        return f"HttpJevClient(model={self._settings.jev_model!r}, url={self._settings.ai_gateway_url!r})"

    def evaluate(self, state: Mapping[str, object], questions: Sequence[Question]) -> JevResult:
        payload = request_payload(self._settings.jev_model, state, questions)
        key = cache_key(payload)
        if self._cache is not None and (hit := self._cache.get(key)) is not None:
            result = hit.model_copy(update={"cached": True, "cost_usd": 0.0, "latency_ms": 0})
            self._log(result, len(questions))
            return result

        secret = self._settings.ai_gateway_api_key.get_secret_value()
        if not secret:
            raise UpstreamError("AI_GATEWAY_API_KEY is not configured")

        started = self._monotonic()
        body = self._post(payload, secret)
        answers = _normalise(body.get("answers"), questions)
        input_tokens = _usage_input_tokens(body)
        if input_tokens is None:
            # The call was paid for; an estimate keeps the budget honest when usage is missing.
            logger.warning("jev_usage_missing; using the input token estimate")
            input_tokens = estimate_input_tokens(state, questions)
        latency_ms = max(0, round((self._monotonic() - started) * 1000))
        result = JevResult(
            answers=answers,
            model=self._settings.jev_model,
            input_tokens=input_tokens,
            cost_usd=_cost_usd(input_tokens, self._settings.jev_input_usd_per_million),
            latency_ms=latency_ms,
            cached=False,
        )
        if self._cache is not None:
            self._cache.put(key, result)
        self._log(result, len(questions))
        return result

    def _post(self, payload: Mapping[str, object], secret: str) -> dict[str, object]:
        headers = {"Authorization": f"Bearer {secret}"}
        try:
            with httpx.Client(
                timeout=self._settings.jev_timeout_s,
                follow_redirects=False,
                trust_env=False,
                transport=self._transport,
            ) as client:
                response = client.post(self._settings.ai_gateway_url, json=payload, headers=headers)
                for _ in range(UNAVAILABLE_RETRIES):
                    if response.status_code != 503:
                        break
                    # A lone gateway 503 usually clears within seconds.
                    self._sleep(UNAVAILABLE_PAUSE_S)
                    response = client.post(self._settings.ai_gateway_url, json=payload, headers=headers)
        except httpx.HTTPError as exc:
            # Only the exception type: httpx errors carry the request, and the request carries the key.
            logger.warning("jev_transport_error type=%s", type(exc).__name__)
            raise UpstreamError(f"Jev request failed ({type(exc).__name__})") from None

        status = response.status_code
        if status == 503:
            raise UpstreamError("Jev is unavailable (HTTP 503 after retries)")
        if status == 429:
            seconds = _retry_after_seconds(response)
            raise BudgetExceeded(f"Jev rate limit reached; retry after {seconds} seconds")
        if status != 200:
            raise UpstreamError(f"Jev returned HTTP {status}")
        try:
            body: object = response.json()
        except ValueError:
            raise UpstreamError("Jev returned invalid JSON") from None
        if not isinstance(body, dict):
            raise UpstreamError("Jev returned invalid JSON")
        return cast("dict[str, object]", body)

    @staticmethod
    def _log(result: JevResult, question_count: int) -> None:
        logger.info(
            "jev_evaluate model=%s questions=%d input_tokens=%d cost_usd=%.6f latency_ms=%d cached=%s",
            result.model,
            question_count,
            result.input_tokens,
            result.cost_usd,
            result.latency_ms,
            result.cached,
        )


# --------------------------------------------------------------------------- fakes


def _select(answers: Mapping[str, float], questions: Sequence[Question], source: str) -> dict[str, float]:
    selected: dict[str, float] = {}
    for question in questions:
        if question.id not in answers:
            raise UpstreamError(f"no {source} Jev answer for {question.id}")
        selected[question.id] = answers[question.id]
    return selected


class _FixtureFile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    state_key: str = Field(pattern=r"^[0-9a-f]{64}$")
    answers: dict[str, float]
    input_tokens: int = Field(default=0, ge=0)

    def checked(self) -> _FixtureFile:
        for question_id, probability in self.answers.items():
            if _probability(probability) is None:
                raise ValueError(f"probability for {question_id} must be within 0..1")
        return self


class FixtureJev:
    """Replays recorded Jev answers so evals and demos run offline at $0."""

    def __init__(
        self,
        responses: Mapping[str, Mapping[str, float]],
        *,
        input_tokens: Mapping[str, int] | None = None,
    ) -> None:
        self._responses = {key: dict(answers) for key, answers in responses.items()}
        self._input_tokens = dict(input_tokens or {})

    @classmethod
    def from_dir(cls, directory: Path) -> FixtureJev:
        responses: dict[str, dict[str, float]] = {}
        tokens: dict[str, int] = {}
        for path in sorted(directory.glob("*.json")):
            try:
                fixture = _FixtureFile.model_validate_json(path.read_text(encoding="utf-8")).checked()
            except ValueError as exc:
                raise ValueError(f"invalid Jev fixture {path.name}: {exc}") from exc
            if fixture.state_key in responses:
                raise ValueError(f"duplicate Jev fixture for state {fixture.state_key} in {path.name}")
            responses[fixture.state_key] = dict(fixture.answers)
            tokens[fixture.state_key] = fixture.input_tokens
        return cls(responses, input_tokens=tokens)

    def evaluate(self, state: Mapping[str, object], questions: Sequence[Question]) -> JevResult:
        key = state_key(state)
        recorded = self._responses.get(key)
        if recorded is None:
            raise UpstreamError("no recorded Jev answers for this use case")
        input_tokens = self._input_tokens.get(key, 0)
        return JevResult(
            answers=_select(recorded, questions, "recorded"),
            model="fixture",
            input_tokens=input_tokens,
            cost_usd=_cost_usd(input_tokens, DEFAULT_INPUT_USD_PER_MILLION),
            latency_ms=0,
            cached=False,
        )


def record_fixture(directory: Path, state: Mapping[str, object], result: JevResult) -> Path:
    """Save a live answer for FixtureJev; sorted, indented JSON keeps recordings diffable."""
    directory.mkdir(parents=True, exist_ok=True)
    key = state_key(state)
    path = directory / f"{key}.json"
    body = {"state_key": key, "answers": result.answers, "input_tokens": result.input_tokens}
    _atomic_write_text(path, json.dumps(body, sort_keys=True, indent=2, ensure_ascii=False) + "\n")
    return path


class StaticJev:
    """Same answers for every use case: lets tests pin a probability without recording anything."""

    def __init__(
        self,
        default: float = 0.0,
        overrides: Mapping[str, float] | None = None,
        *,
        input_tokens: int = 1000,
    ) -> None:
        for name, value in [("default", default), *(overrides or {}).items()]:
            if _probability(value) is None:
                raise ValueError(f"probability for {name} must be within 0..1")
        if input_tokens < 0:
            raise ValueError("input_tokens must be non-negative")
        self._default = float(default)
        self._overrides = {key: float(value) for key, value in (overrides or {}).items()}
        self._input_tokens = input_tokens

    def evaluate(self, state: Mapping[str, object], questions: Sequence[Question]) -> JevResult:
        return JevResult(
            answers={q.id: self._overrides.get(q.id, self._default) for q in questions},
            model="static",
            input_tokens=self._input_tokens,
            cost_usd=_cost_usd(self._input_tokens, DEFAULT_INPUT_USD_PER_MILLION),
            latency_ms=0,
            cached=False,
        )
