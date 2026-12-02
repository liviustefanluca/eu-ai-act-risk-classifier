"""Wires the questions, Jev and the policy into one classification run."""

from __future__ import annotations

from .jev import estimate_input_tokens
from .policy import decide, load_policy
from .ports import JevClient
from .questions import CORPUS_VERSION, QUESTIONS_VERSION, get_questions
from .types import EngineRun, PolicyConfig, UseCaseIn

DEFAULT_USD_PER_MILLION = 0.042


def jev_state(use_case: UseCaseIn) -> dict[str, object]:
    """Exactly what Jev sees. Field names are self-explanatory, so no extra framing is added."""
    return {"ai_system": use_case.model_dump(mode="json")}


class ClassifierEngine:
    def __init__(self, jev: JevClient, policy: PolicyConfig, *, usd_per_million: float) -> None:
        self._jev = jev
        self._policy = policy
        self._usd_per_million = usd_per_million
        self._questions = get_questions()

    @property
    def policy(self) -> PolicyConfig:
        return self._policy

    def estimate_cost_usd(self, use_case: UseCaseIn) -> float:
        tokens = estimate_input_tokens(jev_state(use_case), self._questions)
        return tokens * self._usd_per_million / 1e6

    def run(self, use_case: UseCaseIn) -> EngineRun:
        result = self._jev.evaluate(jev_state(use_case), self._questions)
        return EngineRun(
            decision=decide(result.answers, use_case, self._policy),
            jev=result,
            corpus_version=CORPUS_VERSION,
            questions_version=QUESTIONS_VERSION,
        )


def build_engine(
    jev: JevClient,
    policy: PolicyConfig | None = None,
    *,
    usd_per_million: float = DEFAULT_USD_PER_MILLION,
) -> ClassifierEngine:
    return ClassifierEngine(jev, policy or load_policy(), usd_per_million=usd_per_million)
