"""Threshold sweep: re-apply the policy to recorded answers over a grid of thresholds.

Jev's probabilities do not depend on the thresholds, so each case's recorded answers are replayed
once (fixtures, $0) and only `policy.decide` runs per grid point. Rows are sorted by positive recall
(desc), then abstention (asc): the best setting catches every positive while asking humans least.
"""

from __future__ import annotations

import argparse
import itertools
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from classifier.ports import Engine
from classifier.types import Decision, DomainError, PolicyConfig, UseCaseIn
from evals.metrics import EvalCase, Metrics, compute_metrics
from evals.run_eval import DEFAULT_CASES, SetupError, load_cases, make_engine

TRIGGER_YES = (0.5, 0.6, 0.7, 0.8)
TRIGGER_NO = (0.05, 0.1, 0.15, 0.25)
EXCEPTION_YES = (0.7, 0.8, 0.85, 0.9)

DecideFn = Callable[[Mapping[str, float], UseCaseIn, PolicyConfig], Decision]


@dataclass(frozen=True)
class SweepRow:
    config: PolicyConfig
    metrics: Metrics
    current: bool


def grid_configs() -> list[PolicyConfig]:
    """Every valid grid point; combinations with trigger_no >= trigger_yes are skipped."""
    return [
        PolicyConfig(version=f"sweep-{ty}-{tn}-{ey}", trigger_yes=ty, trigger_no=tn, exception_yes=ey)
        for ty, tn, ey in itertools.product(TRIGGER_YES, TRIGGER_NO, EXCEPTION_YES)
        if tn < ty
    ]


def same_thresholds(a: PolicyConfig, b: PolicyConfig) -> bool:
    return (
        math.isclose(a.trigger_yes, b.trigger_yes)
        and math.isclose(a.trigger_no, b.trigger_no)
        and math.isclose(a.exception_yes, b.exception_yes)
    )


def _sort_key(row: SweepRow) -> tuple[float, float, float]:
    m = row.metrics
    return (-(m.positive_recall or 0.0), m.abstention_rate or 0.0, -(m.exact_accuracy or 0.0))


def sweep(
    answers: Sequence[tuple[EvalCase, Mapping[str, float]]],
    configs: Sequence[PolicyConfig],
    decide: DecideFn,
    current: PolicyConfig,
) -> list[SweepRow]:
    """Score every config. The current policy is always included, even when it is off the grid."""
    candidates = list(configs)
    if not any(same_thresholds(c, current) for c in candidates):
        candidates.append(current)
    rows = [
        SweepRow(
            config=config,
            metrics=compute_metrics([(case, decide(a, case.input, config)) for case, a in answers]),
            current=same_thresholds(config, current),
        )
        for config in candidates
    ]
    return sorted(rows, key=_sort_key)


def recorded_answers(
    cases: Sequence[EvalCase], engine: Engine
) -> tuple[list[tuple[EvalCase, Mapping[str, float]]], list[str]]:
    """Replay each case once through the fixture-backed engine to recover Jev's recorded answers.

    Going through the engine keeps the lookup (jev_state -> state key -> fixture) in one place
    instead of re-implementing the fixture format here.
    """
    found: list[tuple[EvalCase, Mapping[str, float]]] = []
    missing: list[str] = []
    for case in cases:
        try:
            found.append((case, engine.run(case.input).jev.answers))
        except DomainError as exc:
            missing.append(f"{case.id} ({exc.code}: {exc.message})")
    return found, missing


def _fmt(value: float | None) -> str:
    return "  n/a" if value is None else f"{value:.3f}"


def format_rows(rows: Sequence[SweepRow]) -> str:
    header = (
        f"{'trig_yes':>8} {'trig_no':>7} {'exc_yes':>7}  {'recall':>6} {'strict':>6} "
        f"{'prec':>6} {'abstain':>7} {'exact':>6} {'FN':>3}"
    )
    lines = [header, "-" * len(header)]
    for row in rows:
        c, m = row.config, row.metrics
        lines.append(
            f"{c.trigger_yes:>8.2f} {c.trigger_no:>7.2f} {c.exception_yes:>7.2f}  "
            f"{_fmt(m.positive_recall):>6} {_fmt(m.strict_positive_recall):>6} "
            f"{_fmt(m.positive_precision):>6} {_fmt(m.abstention_rate):>7} {_fmt(m.exact_accuracy):>6} "
            f"{len(m.false_negatives):>3}" + ("  <- current policy.yaml" if row.current else "")
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.sweep", description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    args = parser.parse_args(argv)

    from classifier.policy import decide, load_policy

    try:
        golden = load_cases(args.cases)
        engine = make_engine(live=False)
    except SetupError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    answers, missing = recorded_answers(golden.cases, engine)
    if missing:
        print("error: no recorded answers for: " + "; ".join(missing), file=sys.stderr)
        return 2

    current = load_policy()
    rows = sweep(answers, grid_configs(), decide, current)
    print(f"golden set {golden.version}, {len(answers)} cases, current policy {current.version}")
    print(format_rows(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
