from __future__ import annotations

from classifier.engine import build_engine, jev_state
from classifier.jev import StaticJev
from classifier.questions import CORPUS_VERSION, QUESTIONS_VERSION
from classifier.types import Outcome, PolicyConfig, UseCaseIn

UC = UseCaseIn(
    name="CV screener",
    description="Ranks incoming job applications and rejects the lowest scoring ones automatically.",
    intended_purpose="Shortlist candidates for interviews",
)


def test_engine_runs_one_jev_call_and_records_provenance() -> None:
    run = build_engine(StaticJev(0.0, {"annex3_4a_recruitment": 0.95})).run(UC)
    assert run.decision.outcome is Outcome.HIGH_RISK
    assert run.corpus_version == CORPUS_VERSION
    assert run.questions_version == QUESTIONS_VERSION
    assert run.jev.cost_usd > 0


def test_engine_uses_the_given_policy() -> None:
    strict = PolicyConfig(version="strict", trigger_yes=0.99, trigger_no=0.01, exception_yes=0.99)
    run = build_engine(StaticJev(0.0, {"annex3_4a_recruitment": 0.95}), strict).run(UC)
    assert run.decision.outcome is Outcome.NEEDS_LEGAL_REVIEW
    assert run.decision.policy_version == "strict"


def test_cost_estimate_is_positive_and_bounded() -> None:
    estimate = build_engine(StaticJev()).estimate_cost_usd(UC)
    assert 0 < estimate < 0.01


def test_jev_state_is_the_use_case_and_nothing_else() -> None:
    assert jev_state(UC) == {"ai_system": UC.model_dump(mode="json")}
