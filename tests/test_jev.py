from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr

from classifier import jev
from classifier.jev import (
    FileCache,
    FixtureJev,
    HttpJevClient,
    MemoryCache,
    StaticJev,
    cache_key,
    estimate_input_tokens,
    record_fixture,
    request_payload,
    state_key,
)
from classifier.settings import Settings
from classifier.types import BudgetExceeded, JevResult, Question, QuestionKind, UpstreamError

SENTINEL_KEY = "sk-sentinel-DO-NOT-LEAK-4f1c9e"
URL = "https://gateway.test/v1/evaluate"
STATE: dict[str, object] = {"name": "CV screener", "description": "Ranks job applicants for recruiters."}


def make_questions() -> list[Question]:
    return [
        Question(
            id="annex3_employment",
            kind=QuestionKind.ANNEX_III,
            corpus_id="annex3_4_a",
            instructions="Is the system used to recruit or select natural persons?",
        ),
        Question(
            id="art5_social_scoring",
            kind=QuestionKind.PROHIBITED,
            corpus_id="art5_1_c",
            instructions="Does the system evaluate people over time based on social behaviour?",
        ),
    ]


def make_settings(key: str = SENTINEL_KEY) -> Settings:
    return Settings(
        _env_file=None,  # pyright: ignore[reportCallIssue]  # init-only kwarg; skips a local .env
        ai_gateway_url=URL,
        ai_gateway_api_key=SecretStr(key),
        jev_input_usd_per_million=0.042,
        jev_timeout_s=5,
    )


def ok_body(**overrides: object) -> dict[str, object]:
    body: dict[str, object] = {
        "answers": {
            "annex3_employment": {"type": "boolean", "probability": 0.93},
            "art5_social_scoring": {"type": "boolean", "probability": 0.02},
            "extra_id": {"type": "boolean", "probability": 0.5},
        },
        "usage": {"inputTokens": 4210, "outputTokens": 0},
    }
    body.update(overrides)
    return body


class Recorder:
    """MockTransport handler that replays a list of responses and records every request."""

    def __init__(self, *responses: httpx.Response | Callable[[httpx.Request], httpx.Response]) -> None:
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        item = self.responses.pop(0)
        return item(request) if callable(item) else item


def make_client(
    recorder: Recorder,
    *,
    key: str = SENTINEL_KEY,
    cache: jev.JevCache | None = None,
    sleeps: list[float] | None = None,
) -> HttpJevClient:
    clock = iter([10.0, 10.25, 20.0, 20.5, 30.0, 30.1])
    return HttpJevClient(
        make_settings(key),
        cache=cache,
        transport=httpx.MockTransport(recorder),
        sleep=(sleeps.append if sleeps is not None else lambda _s: None),
        monotonic=lambda: next(clock),
    )


# --------------------------------------------------------------------------- wire format


def test_request_body_has_model_state_questions_and_provider_options() -> None:
    recorder = Recorder(httpx.Response(200, json=ok_body()))
    make_client(recorder).evaluate(STATE, make_questions())

    body = json.loads(recorder.requests[0].content)
    assert recorder.requests[0].method == "POST"
    assert str(recorder.requests[0].url) == URL
    assert body == {
        "model": "typesafe-ai/jev",
        "state": STATE,
        "questions": {
            "annex3_employment": {
                "type": "boolean",
                "instructions": "Is the system used to recruit or select natural persons?",
            },
            "art5_social_scoring": {
                "type": "boolean",
                "instructions": "Does the system evaluate people over time based on social behaviour?",
            },
        },
        "providerOptions": {"gateway": {"disallowPromptTraining": True, "only": ["typesafe-ai"]}},
    }


def test_request_sends_bearer_authorization() -> None:
    recorder = Recorder(httpx.Response(200, json=ok_body()))
    make_client(recorder).evaluate(STATE, make_questions())
    assert recorder.requests[0].headers["authorization"] == f"Bearer {SENTINEL_KEY}"


def test_request_payload_rejects_duplicate_question_ids() -> None:
    question = make_questions()[0]
    with pytest.raises(ValueError, match="duplicate"):
        request_payload("typesafe-ai/jev", STATE, [question, question])


# --------------------------------------------------------------------------- success path


def test_success_parses_probabilities_and_bills_input_tokens(caplog: pytest.LogCaptureFixture) -> None:
    recorder = Recorder(httpx.Response(200, json=ok_body()))
    with caplog.at_level(logging.INFO, logger="classifier.jev"):
        result = make_client(recorder).evaluate(STATE, make_questions())

    assert result.answers == {"annex3_employment": 0.93, "art5_social_scoring": 0.02}
    assert result.model == "typesafe-ai/jev"
    assert result.input_tokens == 4210
    assert result.cost_usd == pytest.approx(4210 * 0.042 / 1e6)
    assert result.latency_ms == 250
    assert result.cached is False
    log = caplog.text
    assert "questions=2" in log
    assert "cached=False" in log
    assert "CV screener" not in log
    assert SENTINEL_KEY not in log


def test_integer_probabilities_are_accepted() -> None:
    body = ok_body(
        answers={
            "annex3_employment": {"type": "boolean", "probability": 1},
            "art5_social_scoring": {"type": "boolean", "probability": 0},
        }
    )
    result = make_client(Recorder(httpx.Response(200, json=body))).evaluate(STATE, make_questions())
    assert result.answers == {"annex3_employment": 1.0, "art5_social_scoring": 0.0}


@pytest.mark.parametrize(
    "usage", [None, {}, {"inputTokens": "4210"}, {"inputTokens": True}, {"inputTokens": -1}]
)
def test_missing_usage_bills_the_estimate_not_zero(usage: object) -> None:
    body = ok_body()
    if usage is None:
        del body["usage"]
    else:
        body["usage"] = usage
    result = make_client(Recorder(httpx.Response(200, json=body))).evaluate(STATE, make_questions())

    expected = estimate_input_tokens(STATE, make_questions())
    assert result.input_tokens == expected
    assert result.cost_usd == pytest.approx(expected * 0.042 / 1e6)
    assert result.cost_usd > 0


def test_estimate_is_body_bytes_plus_overhead() -> None:
    payload = request_payload("typesafe-ai/jev", STATE, make_questions())
    body_bytes = len(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
    assert estimate_input_tokens(STATE, make_questions()) == body_bytes + 1000


def test_no_questions_still_round_trips() -> None:
    recorder = Recorder(httpx.Response(200, json={"answers": {}, "usage": {"inputTokens": 10}}))
    result = make_client(recorder).evaluate(STATE, [])
    assert result.answers == {}


# --------------------------------------------------------------------------- cache


def test_cache_hit_is_free_and_makes_no_http_call() -> None:
    cache = MemoryCache()
    first = make_client(Recorder(httpx.Response(200, json=ok_body())), cache=cache).evaluate(
        STATE, make_questions()
    )
    assert first.cost_usd > 0

    empty = Recorder()
    second = make_client(empty, cache=cache).evaluate(STATE, make_questions())

    assert empty.requests == []
    assert second.cached is True
    assert second.cost_usd == 0.0
    assert second.latency_ms == 0
    assert second.answers == first.answers
    assert second.input_tokens == first.input_tokens


def test_cache_hit_works_without_an_api_key() -> None:
    cache = MemoryCache()
    make_client(Recorder(httpx.Response(200, json=ok_body())), cache=cache).evaluate(STATE, make_questions())
    result = make_client(Recorder(), key="", cache=cache).evaluate(STATE, make_questions())
    assert result.cached is True


def test_cache_key_changes_when_instructions_change() -> None:
    questions = make_questions()
    reworded = [questions[0].model_copy(update={"instructions": questions[0].instructions + " Explain."})]
    original = cache_key(request_payload("typesafe-ai/jev", STATE, questions[:1]))
    assert original != cache_key(request_payload("typesafe-ai/jev", STATE, reworded))
    assert original == cache_key(
        request_payload("typesafe-ai/jev", dict(reversed(STATE.items())), questions[:1])
    )


def test_cache_key_changes_with_model_and_state() -> None:
    questions = make_questions()
    base = cache_key(request_payload("typesafe-ai/jev", STATE, questions))
    assert base != cache_key(request_payload("typesafe-ai/jev-2", STATE, questions))
    assert base != cache_key(request_payload("typesafe-ai/jev", {**STATE, "sector": "HR"}, questions))


def test_state_key_ignores_key_order_and_is_sha256() -> None:
    key = state_key(STATE)
    assert key == state_key(dict(reversed(STATE.items())))
    assert len(key) == 64
    assert key != state_key({**STATE, "name": "Other"})


def test_failed_call_is_not_cached() -> None:
    cache = MemoryCache()
    with pytest.raises(UpstreamError):
        make_client(Recorder(httpx.Response(500)), cache=cache).evaluate(STATE, make_questions())
    assert len(cache) == 0


# --------------------------------------------------------------------------- upstream failures


def test_missing_api_key_is_an_upstream_error_without_a_call() -> None:
    recorder = Recorder()
    with pytest.raises(UpstreamError, match="AI_GATEWAY_API_KEY is not configured"):
        make_client(recorder, key="").evaluate(STATE, make_questions())
    assert recorder.requests == []


def test_503_then_200_retries_after_a_pause() -> None:
    sleeps: list[float] = []
    recorder = Recorder(httpx.Response(503), httpx.Response(200, json=ok_body()))
    result = make_client(recorder, sleeps=sleeps).evaluate(STATE, make_questions())
    assert result.answers["annex3_employment"] == 0.93
    assert sleeps == [2.0]
    assert len(recorder.requests) == 2


def test_503_three_times_is_an_upstream_error() -> None:
    sleeps: list[float] = []
    recorder = Recorder(httpx.Response(503), httpx.Response(503), httpx.Response(503))
    with pytest.raises(UpstreamError, match="503"):
        make_client(recorder, sleeps=sleeps).evaluate(STATE, make_questions())
    assert len(recorder.requests) == 3
    assert sleeps == [2.0, 2.0]


@pytest.mark.parametrize(
    ("header", "seconds"),
    [({"Retry-After": "120"}, 120), ({}, 30), ({"Retry-After": "1"}, 5), ({"Retry-After": "99999"}, 3600)],
)
def test_429_is_budget_exceeded_with_retry_after(header: dict[str, str], seconds: int) -> None:
    recorder = Recorder(httpx.Response(429, headers=header))
    with pytest.raises(BudgetExceeded, match=f"retry after {seconds} seconds"):
        make_client(recorder).evaluate(STATE, make_questions())
    assert len(recorder.requests) == 1


def test_429_with_unparseable_retry_after_uses_default() -> None:
    recorder = Recorder(httpx.Response(429, headers={"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"}))
    with pytest.raises(BudgetExceeded, match="retry after 30 seconds"):
        make_client(recorder).evaluate(STATE, make_questions())


@pytest.mark.parametrize("status", [500, 401, 302])
def test_other_status_is_upstream_error(status: int) -> None:
    with pytest.raises(UpstreamError, match=f"Jev returned HTTP {status}"):
        make_client(Recorder(httpx.Response(status))).evaluate(STATE, make_questions())


def test_timeout_is_upstream_error() -> None:
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    with pytest.raises(UpstreamError, match="ReadTimeout"):
        make_client(Recorder(boom)).evaluate(STATE, make_questions())


def test_connection_error_is_upstream_error() -> None:
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(UpstreamError, match="ConnectError") as excinfo:
        make_client(Recorder(boom)).evaluate(STATE, make_questions())
    assert excinfo.value.__cause__ is None
    assert excinfo.value.__suppress_context__ is True


@pytest.mark.parametrize("content", [b"not json", b"[1, 2]"])
def test_invalid_json_is_upstream_error(content: bytes) -> None:
    with pytest.raises(UpstreamError, match="invalid JSON"):
        make_client(Recorder(httpx.Response(200, content=content))).evaluate(STATE, make_questions())


def test_missing_answers_object_is_upstream_error() -> None:
    body = ok_body(answers=None)
    with pytest.raises(UpstreamError, match="no answers"):
        make_client(Recorder(httpx.Response(200, json=body))).evaluate(STATE, make_questions())


@pytest.mark.parametrize(
    "bad_answer",
    [
        None,  # missing id
        "0.9",  # not a dict
        {"type": "boolean", "probability": 1.2},
        {"type": "boolean", "probability": -0.1},
        {"type": "boolean", "probability": True},
        {"type": "boolean", "probability": "0.9"},
        {"type": "boolean"},
        {"type": "choice", "probability": 0.5},
    ],
    ids=["missing", "not-dict", "above-1", "below-0", "bool", "string", "absent", "wrong-type"],
)
def test_invalid_answer_is_upstream_error(bad_answer: object) -> None:
    answers: dict[str, object] = {"annex3_employment": {"type": "boolean", "probability": 0.4}}
    if bad_answer is not None:
        answers["art5_social_scoring"] = bad_answer
    body = ok_body(answers=answers)
    with pytest.raises(UpstreamError, match="Invalid Jev answer for art5_social_scoring"):
        make_client(Recorder(httpx.Response(200, json=body))).evaluate(STATE, make_questions())


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_non_finite_probability_is_upstream_error(value: float) -> None:
    body = ok_body(
        answers={
            "annex3_employment": {"type": "boolean", "probability": value},
            "art5_social_scoring": {"type": "boolean", "probability": 0.1},
        }
    )
    raw = json.dumps(body).encode()  # stdlib json writes NaN/Infinity, as a broken upstream might
    with pytest.raises(UpstreamError, match="Invalid Jev answer for annex3_employment"):
        make_client(Recorder(httpx.Response(200, content=raw))).evaluate(STATE, make_questions())


def _failure_handlers() -> list[Recorder]:
    def timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("slow", request=request)

    return [
        Recorder(httpx.Response(500)),
        Recorder(httpx.Response(429, headers={"Retry-After": "60"})),
        Recorder(httpx.Response(503), httpx.Response(503), httpx.Response(503)),
        Recorder(timeout),
        Recorder(httpx.Response(200, content=b"{")),
        Recorder(httpx.Response(200, json=ok_body(answers={}))),
    ]


@pytest.mark.parametrize("recorder", _failure_handlers())
def test_api_key_never_appears_in_errors_or_logs(
    recorder: Recorder, caplog: pytest.LogCaptureFixture
) -> None:
    client = make_client(recorder)
    assert SENTINEL_KEY not in repr(client)
    with (
        caplog.at_level(logging.DEBUG, logger="classifier.jev"),
        pytest.raises((UpstreamError, BudgetExceeded)) as exc,
    ):
        client.evaluate(STATE, make_questions())
    assert SENTINEL_KEY not in str(exc.value)
    assert SENTINEL_KEY not in exc.value.message
    assert SENTINEL_KEY not in repr(exc.value)
    assert SENTINEL_KEY not in caplog.text


# --------------------------------------------------------------------------- caches


def make_result(**overrides: object) -> JevResult:
    values: dict[str, object] = {
        "answers": {"q1": 0.25},
        "model": "typesafe-ai/jev",
        "input_tokens": 100,
        "cost_usd": 0.0000042,
        "latency_ms": 12,
    }
    values.update(overrides)
    return JevResult.model_validate(values)


def test_file_cache_round_trip(tmp_path: Path) -> None:
    cache = FileCache(tmp_path / "nested" / "cache")
    key = "a" * 64
    assert cache.get(key) is None
    cache.put(key, make_result())
    assert (tmp_path / "nested" / "cache" / f"{key}.json").exists()
    assert FileCache(tmp_path / "nested" / "cache").get(key) == make_result()


def test_file_cache_write_is_atomic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache = FileCache(tmp_path)
    key = "b" * 64
    cache.put(key, make_result())

    replaced: list[tuple[str, str]] = []
    real_replace = os.replace

    def spy(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        replaced.append((Path(src).name, Path(dst).name))
        real_replace(src, dst)

    monkeypatch.setattr(jev.os, "replace", spy)
    cache.put(key, make_result(input_tokens=200))
    assert len(replaced) == 1
    assert replaced[0][1] == f"{key}.json"
    assert replaced[0][0] != f"{key}.json"

    def fail(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(jev.os, "replace", fail)
    with pytest.raises(OSError, match="disk full"):
        cache.put(key, make_result(input_tokens=300))

    assert cache.get(key) == make_result(input_tokens=200)
    assert sorted(p.name for p in tmp_path.iterdir()) == [f"{key}.json"]


def test_file_cache_refuses_path_like_keys(tmp_path: Path) -> None:
    cache = FileCache(tmp_path)
    with pytest.raises(ValueError, match="cache key"):
        cache.put("../escape", make_result())
    with pytest.raises(ValueError, match="cache key"):
        cache.get("a/b")


def test_file_cache_treats_corrupt_file_as_miss(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    (tmp_path / "c.json").write_text("{not json", encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="classifier.jev"):
        assert FileCache(tmp_path).get("c") is None
    assert "jev_cache_corrupt" in caplog.text


def test_http_client_stores_result_in_file_cache(tmp_path: Path) -> None:
    cache = FileCache(tmp_path)
    make_client(Recorder(httpx.Response(200, json=ok_body())), cache=cache).evaluate(STATE, make_questions())
    key = cache_key(request_payload("typesafe-ai/jev", STATE, make_questions()))
    stored = cache.get(key)
    assert stored is not None
    assert stored.cached is False
    assert stored.cost_usd > 0


def test_memory_cache_evicts_least_recently_used() -> None:
    cache = MemoryCache(max_items=2)
    cache.put("a", make_result(input_tokens=1))
    cache.put("b", make_result(input_tokens=2))
    assert cache.get("a") is not None  # "a" is now most recent
    cache.put("c", make_result(input_tokens=3))
    assert cache.get("b") is None
    assert cache.get("a") == make_result(input_tokens=1)
    assert cache.get("c") == make_result(input_tokens=3)
    assert len(cache) == 2


def test_memory_cache_needs_room_for_one_item() -> None:
    with pytest.raises(ValueError, match="max_items"):
        MemoryCache(max_items=0)


# --------------------------------------------------------------------------- fixtures and fakes


def test_fixture_jev_from_dir_replays_recordings(tmp_path: Path) -> None:
    key = state_key(STATE)
    (tmp_path / "one.json").write_text(
        json.dumps(
            {
                "state_key": key,
                "answers": {"annex3_employment": 0.9, "art5_social_scoring": 0.1, "other": 0.5},
                "input_tokens": 2000,
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "notes.txt").write_text("ignored", encoding="utf-8")

    result = FixtureJev.from_dir(tmp_path).evaluate(STATE, make_questions())

    assert result.answers == {"annex3_employment": 0.9, "art5_social_scoring": 0.1}
    assert result.model == "fixture"
    assert result.input_tokens == 2000
    assert result.cost_usd == pytest.approx(2000 * 0.042 / 1e6)
    assert result.latency_ms == 0
    assert result.cached is False


def test_fixture_jev_missing_state_is_upstream_error() -> None:
    with pytest.raises(UpstreamError, match="no recorded Jev answers for this use case"):
        FixtureJev({}).evaluate(STATE, make_questions())


def test_fixture_jev_missing_question_is_upstream_error() -> None:
    fake = FixtureJev({state_key(STATE): {"annex3_employment": 0.9}})
    with pytest.raises(UpstreamError, match="art5_social_scoring"):
        fake.evaluate(STATE, make_questions())


def test_fixture_jev_without_token_count_costs_nothing() -> None:
    fake = FixtureJev({state_key(STATE): {"annex3_employment": 0.9, "art5_social_scoring": 0.0}})
    result = fake.evaluate(STATE, make_questions())
    assert result.input_tokens == 0
    assert result.cost_usd == 0.0


@pytest.mark.parametrize(
    "content",
    [
        "{",
        json.dumps({"state_key": "short", "answers": {}}),
        json.dumps({"state_key": "a" * 64, "answers": {"q": 1.5}}),
        json.dumps({"state_key": "a" * 64, "answers": {"q": 0.5}, "input_tokens": -1}),
    ],
)
def test_fixture_jev_rejects_invalid_files(tmp_path: Path, content: str) -> None:
    (tmp_path / "bad.json").write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match=r"invalid Jev fixture bad\.json"):
        FixtureJev.from_dir(tmp_path)


def test_fixture_jev_rejects_duplicate_states(tmp_path: Path) -> None:
    body = json.dumps({"state_key": "a" * 64, "answers": {"q": 0.5}})
    (tmp_path / "a.json").write_text(body, encoding="utf-8")
    (tmp_path / "b.json").write_text(body, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        FixtureJev.from_dir(tmp_path)


def test_record_fixture_round_trips_through_fixture_jev(tmp_path: Path) -> None:
    live = JevResult(
        answers={"annex3_employment": 0.81, "art5_social_scoring": 0.03},
        model="typesafe-ai/jev",
        input_tokens=3100,
        cost_usd=3100 * 0.042 / 1e6,
        latency_ms=900,
    )
    path = record_fixture(tmp_path / "fixtures", STATE, live)

    assert path == tmp_path / "fixtures" / f"{state_key(STATE)}.json"
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "state_key": state_key(STATE),
        "answers": live.answers,
        "input_tokens": 3100,
    }
    replayed = FixtureJev.from_dir(tmp_path / "fixtures").evaluate(STATE, make_questions())
    assert replayed.answers == live.answers
    assert replayed.input_tokens == 3100
    assert replayed.cost_usd == pytest.approx(live.cost_usd)


def test_static_jev_applies_overrides_and_default() -> None:
    fake = StaticJev(0.1, {"annex3_employment": 0.95}, input_tokens=2000)
    result = fake.evaluate({"anything": "at all"}, make_questions())
    assert result.answers == {"annex3_employment": 0.95, "art5_social_scoring": 0.1}
    assert result.model == "static"
    assert result.cost_usd == pytest.approx(2000 * 0.042 / 1e6)
    assert result.cached is False
    assert fake.evaluate({"other": "state"}, make_questions()).answers == result.answers


def test_static_jev_defaults_to_no() -> None:
    result = StaticJev().evaluate(STATE, make_questions())
    assert set(result.answers.values()) == {0.0}
    assert result.input_tokens == 1000


@pytest.mark.parametrize(
    ("default", "overrides", "tokens"), [(1.5, None, 0), (0.0, {"q": -0.1}, 0), (0.0, None, -1)]
)
def test_static_jev_rejects_invalid_configuration(
    default: float, overrides: dict[str, float] | None, tokens: int
) -> None:
    with pytest.raises(ValueError):
        StaticJev(default, overrides, input_tokens=tokens)
