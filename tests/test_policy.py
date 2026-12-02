from __future__ import annotations

import pytest
from pydantic import ValidationError

from classifier.policy import decide, load_policy, verdict_for
from classifier.question_ids import QUESTION_IDS
from classifier.types import Outcome, PolicyConfig, QuestionKind, Tri, UseCaseIn, Verdict

CONFIG = PolicyConfig(version="test", trigger_yes=0.6, trigger_no=0.15, exception_yes=0.85)


def use_case(**overrides: object) -> UseCaseIn:
    base: dict[str, object] = {
        "name": "Test system",
        "description": "A system used in tests of the policy.",
        "intended_purpose": "Testing",
    }
    return UseCaseIn.model_validate(base | overrides)


def answers(**probabilities: float) -> dict[str, float]:
    unknown = set(probabilities) - QUESTION_IDS
    assert not unknown, f"unknown question ids {unknown}"
    return {qid: probabilities.get(qid, 0.0) for qid in QUESTION_IDS}


def cited(decision_ids: list[str], *expected: str) -> bool:
    return set(expected) <= set(decision_ids)


def decide_(uc: UseCaseIn | None = None, **probabilities: float):
    return decide(answers(**probabilities), uc or use_case(), CONFIG)


# --------------------------------------------------------------------------- verdicts


@pytest.mark.parametrize(
    ("p", "kind", "expected"),
    [
        (0.6, QuestionKind.ANNEX_III, Verdict.YES),
        (0.59, QuestionKind.ANNEX_III, Verdict.UNCERTAIN),
        (0.15, QuestionKind.ANNEX_III, Verdict.NO),
        (0.84, QuestionKind.EXCEPTION_6_3, Verdict.UNCERTAIN),
        (0.85, QuestionKind.EXCEPTION_6_3, Verdict.YES),
        (0.1, QuestionKind.SCOPE_EXCLUSION, Verdict.NO),
    ],
)
def test_thresholds_are_inclusive_and_asymmetric(p: float, kind: QuestionKind, expected: Verdict) -> None:
    assert verdict_for(p, kind, CONFIG) is expected


def test_policy_config_rejects_inverted_thresholds() -> None:
    with pytest.raises(ValidationError):
        PolicyConfig(version="x", trigger_yes=0.2, trigger_no=0.3)


def test_load_policy_reads_versioned_yaml() -> None:
    assert load_policy().version


def test_missing_answer_is_an_error_not_a_no() -> None:
    incomplete = answers()
    del incomplete["art5_social_scoring"]
    with pytest.raises(ValueError, match="art5_social_scoring"):
        decide(incomplete, use_case(), CONFIG)


# --------------------------------------------------------------------------- outcomes


def test_nothing_established_is_not_high_risk() -> None:
    d = decide_()
    assert d.outcome is Outcome.NOT_HIGH_RISK
    assert d.uncertain == []


def test_art5_prohibited_practice_wins() -> None:
    d = decide_(art5_emotion_workplace_education=0.9, annex3_4a_recruitment=0.9)
    assert d.outcome is Outcome.PROHIBITED
    assert cited([c.corpus_id for c in d.decisive], "art5", "art5_1_f")


def test_art2_scope_exclusion_needs_a_clear_answer() -> None:
    assert decide_(scope_military_defence=0.8).outcome is Outcome.NOT_HIGH_RISK
    d = decide_(scope_military_defence=0.9, art5_manipulation=0.9)
    assert d.outcome is Outcome.OUT_OF_SCOPE
    assert cited([c.corpus_id for c in d.decisive], "art2", "art2_3")


def test_art6_1_needs_both_annex_i_conditions() -> None:
    both = decide_(annex1_product_or_safety_component=0.9, annex1_third_party_conformity=0.9)
    assert both.outcome is Outcome.HIGH_RISK
    assert cited([c.corpus_id for c in both.decisive], "art6_1", "art6_1_a", "art6_1_b")
    one = decide_(annex1_product_or_safety_component=0.9, annex1_third_party_conformity=0.05)
    assert one.outcome is Outcome.NOT_HIGH_RISK


def test_art6_1_unclear_second_condition_goes_to_review() -> None:
    d = decide_(annex1_product_or_safety_component=0.9, annex1_third_party_conformity=0.4)
    assert d.outcome is Outcome.NEEDS_LEGAL_REVIEW


def test_stated_third_party_conformity_counts_as_yes() -> None:
    uc = use_case(third_party_conformity=Tri.YES)
    d = decide_(uc, annex1_product_or_safety_component=0.9, annex1_third_party_conformity=0.0)
    assert d.outcome is Outcome.HIGH_RISK
    step = next(s for s in d.steps if s.question_id == "annex1_third_party_conformity")
    assert step.source == "input"


def test_annex_iii_use_case_is_high_risk() -> None:
    d = decide_(annex3_4a_recruitment=0.95)
    assert d.outcome is Outcome.HIGH_RISK
    assert cited([c.corpus_id for c in d.decisive], "art6_2", "annex3_4_a")


def test_art6_3_exception_applies_when_clear_and_no_profiling() -> None:
    d = decide_(annex3_4a_recruitment=0.9, art6_3a_narrow_procedural=0.9)
    assert d.outcome is Outcome.NOT_HIGH_RISK_ART6_3
    assert cited([o.citation.corpus_id for o in d.obligations], "art6_4", "art49_2")


def test_art6_3_exception_not_claimed_below_exception_threshold() -> None:
    d = decide_(annex3_4a_recruitment=0.9, art6_3a_narrow_procedural=0.8)
    assert d.outcome is Outcome.HIGH_RISK


def test_art6_3_profiling_blocks_exceptions() -> None:
    d = decide_(annex3_4a_recruitment=0.9, art6_3a_narrow_procedural=0.95, profiling_natural_persons=0.9)
    assert d.outcome is Outcome.HIGH_RISK
    assert "art6_3_profiling" in [c.corpus_id for c in d.decisive]


def test_art6_3_possible_profiling_also_blocks_exceptions() -> None:
    d = decide_(annex3_4a_recruitment=0.9, art6_3a_narrow_procedural=0.95, profiling_natural_persons=0.4)
    assert d.outcome is Outcome.HIGH_RISK


def test_stated_profiling_overrides_a_low_probability() -> None:
    uc = use_case(profiles_natural_persons=Tri.YES)
    d = decide_(uc, annex3_4a_recruitment=0.9, art6_3a_narrow_procedural=0.95)
    assert d.outcome is Outcome.HIGH_RISK


def test_stated_no_profiling_is_not_taken_on_trust() -> None:
    uc = use_case(profiles_natural_persons=Tri.NO)
    d = decide_(uc, annex3_4a_recruitment=0.9, art6_3a_narrow_procedural=0.95, profiling_natural_persons=0.9)
    assert d.outcome is Outcome.HIGH_RISK


# --------------------------------------------------------------------------- uncertainty


def test_uncertain_annex_iii_goes_to_review_not_to_not_high_risk() -> None:
    d = decide_(annex3_5b_creditworthiness=0.4)
    assert d.outcome is Outcome.NEEDS_LEGAL_REVIEW
    assert "annex3_5b_creditworthiness" in d.uncertain


def test_uncertain_prohibition_overrides_a_high_risk_finding() -> None:
    d = decide_(annex3_4a_recruitment=0.9, art5_emotion_workplace_education=0.4)
    assert d.outcome is Outcome.NEEDS_LEGAL_REVIEW


def test_uncertain_annex_iii_point_does_not_matter_once_high_risk() -> None:
    d = decide_(annex3_4a_recruitment=0.9, annex3_4b_work_relationships=0.4)
    assert d.outcome is Outcome.HIGH_RISK


def test_scope_exclusion_is_not_reopened_by_doubts() -> None:
    d = decide_(scope_military_defence=0.95, annex3_1a_remote_biometric_id=0.4)
    assert d.outcome is Outcome.OUT_OF_SCOPE


# --------------------------------------------------------------------------- transparency


def test_art50_duty_listed_alongside_not_high_risk() -> None:
    d = decide_(art50_1_interacts_with_people=0.9)
    assert d.outcome is Outcome.NOT_HIGH_RISK
    assert [o.citation.corpus_id for o in d.obligations] == ["art50_1"]


def test_art50_uncertain_duty_is_flagged_as_possible() -> None:
    d = decide_(art50_2_synthetic_content=0.4)
    assert d.obligations[0].text.startswith("Possibly applies")


def test_prohibited_system_gets_no_transparency_duties() -> None:
    d = decide_(art5_social_scoring=0.9, art50_1_interacts_with_people=0.9)
    assert d.obligations == []


def test_every_question_is_recorded_as_a_step() -> None:
    d = decide_()
    assert {s.question_id for s in d.steps} == QUESTION_IDS
    assert d.policy_version == "test"
