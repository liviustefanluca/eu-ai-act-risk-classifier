"""From Jev's probabilities to an AI Act outcome. Pure: no I/O, no clock, no env.

The legal order is fixed here, not left to the model:
    Art. 2 scope -> Art. 5 prohibited -> Art. 6(1) Annex I -> Art. 6(2) Annex III
    -> Art. 6(3) exceptions (blocked by profiling) -> Art. 50 transparency.

Three rules keep it conservative:
1. Triggers (Art. 5, Annex I, Annex III, profiling, Art. 50) count as yes at a lower bar than
   exceptions (Art. 2 exclusions, Art. 6(3)), which must be clear before they lift obligations.
2. A trigger between the yes and no thresholds is "uncertain". Uncertainty that could lead to a
   stricter outcome than the one found sends the case to a person (NEEDS_LEGAL_REVIEW).
3. Facts the user states can only make the outcome stricter (profiling = yes, third-party
   conformity = yes). A stated "no" is still checked against the description.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from functools import lru_cache
from pathlib import Path

import yaml

from .question_ids import QUESTION_SPECS, QuestionSpec
from .questions import citation_for
from .types import (
    OUTCOME_RANK,
    Citation,
    Decision,
    Obligation,
    Outcome,
    PolicyConfig,
    QuestionKind,
    Step,
    Tri,
    UseCaseIn,
    Verdict,
)

POLICY_PATH = Path(__file__).resolve().parent.parent / "policy.yaml"

EXCEPTION_KINDS = frozenset({QuestionKind.SCOPE_EXCLUSION, QuestionKind.EXCEPTION_6_3})


@lru_cache(maxsize=4)
def load_policy(path: Path = POLICY_PATH) -> PolicyConfig:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return PolicyConfig.model_validate(raw)


def verdict_for(probability: float, kind: QuestionKind, config: PolicyConfig) -> Verdict:
    if kind in EXCEPTION_KINDS:
        if probability >= config.exception_yes:
            return Verdict.YES
        return Verdict.NO if probability <= config.trigger_no else Verdict.UNCERTAIN
    if probability >= config.trigger_yes:
        return Verdict.YES
    return Verdict.NO if probability <= config.trigger_no else Verdict.UNCERTAIN


def _stated_fact(spec: QuestionSpec, use_case: UseCaseIn) -> bool:
    """True when the user stated a fact that answers this question with yes."""
    if spec.id == "profiling_natural_persons":
        return use_case.profiles_natural_persons is Tri.YES
    if spec.id == "annex1_third_party_conformity":
        return use_case.third_party_conformity is Tri.YES
    return False


def _steps(answers: Mapping[str, float], use_case: UseCaseIn, config: PolicyConfig) -> list[Step]:
    steps: list[Step] = []
    for spec in QUESTION_SPECS:
        if spec.id not in answers:
            raise ValueError(f"no answer for question {spec.id}")
        if _stated_fact(spec, use_case):
            probability, source = 1.0, "input"
        else:
            probability, source = float(answers[spec.id]), "jev"
        steps.append(
            Step(
                question_id=spec.id,
                kind=spec.kind,
                citation=citation_for(spec.corpus_id),
                probability=probability,
                verdict=verdict_for(probability, spec.kind, config),
                source=source,
            )
        )
    return steps


def _of(steps: Iterable[Step], kind: QuestionKind, verdict: Verdict) -> list[Step]:
    return [s for s in steps if s.kind is kind and s.verdict is verdict]


def _fmt(steps: Iterable[Step]) -> str:
    return ", ".join(f"{s.citation.ref} (p={s.probability:.2f})" for s in steps)


def _cites(steps: Iterable[Step]) -> list[Citation]:
    return [s.citation for s in steps]


def _annex_i(steps: list[Step]) -> Verdict:
    """Art. 6(1) needs both conditions: Annex I product/safety component and third-party assessment."""
    verdicts = [s.verdict for s in steps if s.kind is QuestionKind.ANNEX_I]
    if all(v is Verdict.YES for v in verdicts):
        return Verdict.YES
    if any(v is Verdict.NO for v in verdicts):
        return Verdict.NO
    return Verdict.UNCERTAIN


def decide(answers: Mapping[str, float], use_case: UseCaseIn, config: PolicyConfig) -> Decision:
    steps = _steps(answers, use_case, config)
    k = QuestionKind
    yes = Verdict.YES
    unsure = Verdict.UNCERTAIN

    reasons: list[str] = []
    decisive: list[Citation] = []
    obligations: list[Obligation] = []

    scope_yes = _of(steps, k.SCOPE_EXCLUSION, yes)
    prohibited_yes = _of(steps, k.PROHIBITED, yes)
    prohibited_unsure = _of(steps, k.PROHIBITED, unsure)
    annex_i = _annex_i(steps)
    annex_i_steps = [s for s in steps if s.kind is k.ANNEX_I]
    annex_iii_yes = _of(steps, k.ANNEX_III, yes)
    annex_iii_unsure = _of(steps, k.ANNEX_III, unsure)
    profiling = next(s for s in steps if s.kind is k.PROFILING)
    exceptions_yes = _of(steps, k.EXCEPTION_6_3, yes)

    # 1. Candidate outcome from what is clearly established.
    if scope_yes:
        candidate = Outcome.OUT_OF_SCOPE
        reasons.append(f"Excluded from the AI Act's scope: {_fmt(scope_yes)}.")
        decisive += [citation_for("art2"), *_cites(scope_yes)]
    elif prohibited_yes:
        candidate = Outcome.PROHIBITED
        reasons.append(f"Prohibited practice: {_fmt(prohibited_yes)}.")
        decisive += [citation_for("art5"), *_cites(prohibited_yes)]
    elif annex_i is yes:
        candidate = Outcome.HIGH_RISK
        reasons.append(f"High-risk under Art. 6(1): {_fmt(annex_i_steps)}.")
        decisive += [citation_for("art6_1"), *_cites(annex_i_steps)]
    elif annex_iii_yes:
        if profiling.verdict is not Verdict.NO:
            candidate = Outcome.HIGH_RISK
            why = "profiles natural persons" if profiling.verdict is yes else "may profile natural persons"
            reasons.append(
                f"High-risk under Art. 6(2): {_fmt(annex_iii_yes)}. The system {why} "
                f"(p={profiling.probability:.2f}), so no Art. 6(3) exception can apply."
            )
            decisive += [citation_for("art6_2"), *_cites(annex_iii_yes), profiling.citation]
        elif exceptions_yes:
            candidate = Outcome.NOT_HIGH_RISK_ART6_3
            reasons.append(
                f"Annex III area {_fmt(annex_iii_yes)}, but an Art. 6(3) exception applies: "
                f"{_fmt(exceptions_yes)}."
            )
            decisive += [citation_for("art6_3"), *_cites(annex_iii_yes), *_cites(exceptions_yes)]
            obligations += [
                Obligation(
                    citation=citation_for("art6_4"),
                    text="Document this assessment before placing the system on the market.",
                ),
                Obligation(
                    citation=citation_for("art49_2"),
                    text="Register the system in the EU database before placing it on the market.",
                ),
            ]
        else:
            candidate = Outcome.HIGH_RISK
            reasons.append(
                f"High-risk under Art. 6(2): {_fmt(annex_iii_yes)}; no Art. 6(3) exception is clear."
            )
            decisive += [citation_for("art6_2"), *_cites(annex_iii_yes)]
    else:
        candidate = Outcome.NOT_HIGH_RISK
        reasons.append("No prohibited practice, Annex I product or Annex III use case was established.")

    # 2. Uncertainty that could make the outcome stricter goes to a person.
    stricter_doubts: list[Step] = []
    if candidate is not Outcome.OUT_OF_SCOPE:
        if OUTCOME_RANK[candidate] < OUTCOME_RANK[Outcome.PROHIBITED]:
            stricter_doubts += prohibited_unsure
        if OUTCOME_RANK[candidate] < OUTCOME_RANK[Outcome.HIGH_RISK]:
            if annex_i is unsure:
                stricter_doubts += [s for s in annex_i_steps if s.verdict is not yes]
            stricter_doubts += annex_iii_unsure
    outcome = candidate
    if stricter_doubts:
        outcome = Outcome.NEEDS_LEGAL_REVIEW
        reasons.append(
            f"Needs legal review: the description does not settle {_fmt(stricter_doubts)}, which could make "
            f"it stricter than {candidate.value}."
        )
        decisive += _cites(stricter_doubts)

    # 3. Transparency duties (Art. 50) apply alongside any outcome a system can be placed under.
    if outcome not in (Outcome.PROHIBITED, Outcome.OUT_OF_SCOPE):
        for s in steps:
            if s.kind is k.TRANSPARENCY and s.verdict is not Verdict.NO:
                prefix = "" if s.verdict is yes else "Possibly applies, confirm: "
                obligations.append(Obligation(citation=s.citation, text=f"{prefix}{s.citation.title}."))

    uncertain = [s.question_id for s in steps if s.verdict is unsure]
    return Decision(
        outcome=outcome,
        reasons=reasons,
        decisive=_dedupe(decisive),
        obligations=obligations,
        uncertain=uncertain,
        steps=steps,
        policy_version=config.version,
    )


def _dedupe(citations: list[Citation]) -> list[Citation]:
    seen: set[str] = set()
    out: list[Citation] = []
    for c in citations:
        if c.corpus_id not in seen:
            seen.add(c.corpus_id)
            out.append(c)
    return out
