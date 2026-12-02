"""Eval metrics as pure functions, so the runner and the threshold sweep report the same numbers.

Recall on positives (prohibited or high-risk) is the primary metric: a missed high-risk system loses
its legal obligations silently, while a false alarm or an abstention only costs a human review.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field, model_validator

from classifier.types import Decision, EngineRun, Outcome, UseCaseIn

POSITIVE_OUTCOMES: frozenset[Outcome] = frozenset({Outcome.PROHIBITED, Outcome.HIGH_RISK})

# Abstaining (needs_legal_review) counts as catching a positive: it sends the use case to a human, who
# sees the obligations before anything is final. That is safe, only slower.
CAUGHT_OUTCOMES: frozenset[Outcome] = POSITIVE_OUTCOMES | {Outcome.NEEDS_LEGAL_REVIEW}

# Outcomes that lift obligations. Predicting one of these for a positive case is the dangerous error.
MISSED_OUTCOMES: frozenset[Outcome] = frozenset(
    {Outcome.NOT_HIGH_RISK, Outcome.NOT_HIGH_RISK_ART6_3, Outcome.OUT_OF_SCOPE}
)


class EvalCase(BaseModel):
    """One labelled use case from evals/cases.yaml."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1, max_length=80)
    expected_outcome: Outcome
    expected_citations: tuple[str, ...] = ()
    borderline: bool = False
    note: str = ""
    input: UseCaseIn

    @property
    def positive(self) -> bool:
        return self.expected_outcome in POSITIVE_OUTCOMES


class GoldenSet(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str
    labelled_by: str
    cases: tuple[EvalCase, ...]

    @model_validator(mode="after")
    def _unique_ids(self) -> GoldenSet:
        ids = [c.id for c in self.cases]
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        if duplicates:
            raise ValueError(f"duplicate case ids: {', '.join(duplicates)}")
        return self


@dataclass(frozen=True)
class FalseNegative:
    case_id: str
    expected: Outcome
    predicted: Outcome


@dataclass(frozen=True)
class CitationMiss:
    case_id: str
    missing: tuple[str, ...]


@dataclass(frozen=True)
class Metrics:
    """Ratios are None when their denominator is empty (e.g. precision with no positive predictions)."""

    n: int
    positives: int
    exact_accuracy: float | None
    positive_recall: float | None  # caught = prohibited, high_risk or needs_legal_review
    strict_positive_recall: float | None  # caught = prohibited or high_risk only
    prohibited_recall: float | None  # caught = prohibited or needs_legal_review
    strict_prohibited_recall: float | None  # caught = prohibited only
    positive_precision: float | None  # predicted prohibited/high_risk that were expected positive
    abstention_rate: float | None
    citation_hit_rate: float | None  # over cases that list expected citations
    false_negatives: tuple[FalseNegative, ...]
    citation_misses: tuple[CitationMiss, ...]


@dataclass(frozen=True)
class RunStats:
    n: int
    total_cost_usd: float
    mean_cost_usd: float
    total_latency_ms: int
    mean_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    cached: int


def ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def cited_ids(decision: Decision) -> frozenset[str]:
    """Everything the decision cites: decisive provisions and the provisions behind each obligation."""
    return frozenset(c.corpus_id for c in decision.decisive) | frozenset(
        o.citation.corpus_id for o in decision.obligations
    )


def is_false_negative(expected: Outcome, predicted: Outcome) -> bool:
    return expected in POSITIVE_OUTCOMES and predicted in MISSED_OUTCOMES


def compute_metrics(pairs: Sequence[tuple[EvalCase, Decision]]) -> Metrics:
    n = len(pairs)
    exact = sum(1 for case, d in pairs if d.outcome == case.expected_outcome)

    positives = [(case, d) for case, d in pairs if case.positive]
    caught = sum(1 for _, d in positives if d.outcome in CAUGHT_OUTCOMES)
    strict_caught = sum(1 for _, d in positives if d.outcome in POSITIVE_OUTCOMES)

    prohibited = [d for case, d in pairs if case.expected_outcome == Outcome.PROHIBITED]
    prohibited_caught = sum(
        1 for d in prohibited if d.outcome in {Outcome.PROHIBITED, Outcome.NEEDS_LEGAL_REVIEW}
    )
    prohibited_strict = sum(1 for d in prohibited if d.outcome == Outcome.PROHIBITED)

    predicted_positive = [case for case, d in pairs if d.outcome in POSITIVE_OUTCOMES]
    true_positive = sum(1 for case in predicted_positive if case.positive)

    abstained = sum(1 for _, d in pairs if d.outcome == Outcome.NEEDS_LEGAL_REVIEW)

    with_citations = [(case, d) for case, d in pairs if case.expected_citations]
    misses: list[CitationMiss] = []
    for case, d in with_citations:
        missing = tuple(sorted(set(case.expected_citations) - cited_ids(d)))
        if missing:
            misses.append(CitationMiss(case.id, missing))

    false_negatives = tuple(
        FalseNegative(case.id, case.expected_outcome, d.outcome)
        for case, d in pairs
        if is_false_negative(case.expected_outcome, d.outcome)
    )

    return Metrics(
        n=n,
        positives=len(positives),
        exact_accuracy=ratio(exact, n),
        positive_recall=ratio(caught, len(positives)),
        strict_positive_recall=ratio(strict_caught, len(positives)),
        prohibited_recall=ratio(prohibited_caught, len(prohibited)),
        strict_prohibited_recall=ratio(prohibited_strict, len(prohibited)),
        positive_precision=ratio(true_positive, len(predicted_positive)),
        abstention_rate=ratio(abstained, n),
        citation_hit_rate=ratio(len(with_citations) - len(misses), len(with_citations)),
        false_negatives=false_negatives,
        citation_misses=tuple(misses),
    )


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile (q in 0..100); 0.0 for no values."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (len(ordered) - 1) * q / 100
    low, high = math.floor(rank), math.ceil(rank)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def run_stats(runs: Sequence[EngineRun]) -> RunStats:
    costs = [r.jev.cost_usd for r in runs]
    latencies = [float(r.jev.latency_ms) for r in runs]
    n = len(runs)
    return RunStats(
        n=n,
        total_cost_usd=sum(costs),
        mean_cost_usd=sum(costs) / n if n else 0.0,
        total_latency_ms=sum(r.jev.latency_ms for r in runs),
        mean_latency_ms=sum(latencies) / n if n else 0.0,
        p50_latency_ms=percentile(latencies, 50),
        p95_latency_ms=percentile(latencies, 95),
        cached=sum(1 for r in runs if r.jev.cached),
    )
