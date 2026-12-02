"""Run the golden set through the engine and gate on recall of prohibited and high-risk cases.

`--fixture` (default) replays answers recorded in evals/fixtures, so it costs nothing and is
deterministic. `--live` calls Jev (through a file cache) and records each case's answers as a fixture.

Exit codes: 0 gate passed, 1 gate failed (or a case errored), 2 setup problem.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import yaml
from pydantic import ValidationError

from classifier.ports import Engine
from classifier.types import DomainError, EngineRun
from evals.metrics import (
    EvalCase,
    GoldenSet,
    Metrics,
    RunStats,
    compute_metrics,
    is_false_negative,
    run_stats,
)

EVALS_DIR = Path(__file__).resolve().parent
DEFAULT_CASES = EVALS_DIR / "cases.yaml"
FIXTURES_DIR = EVALS_DIR / "fixtures"
CACHE_DIR = EVALS_DIR / ".cache"
DEFAULT_JSON = EVALS_DIR / "results" / "latest.json"
DEFAULT_MIN_RECALL = 0.95


class SetupError(Exception):
    """The eval cannot start (missing key, no recorded answers, bad cases file)."""


@dataclass(frozen=True)
class CaseResult:
    case: EvalCase
    run: EngineRun | None
    error: str | None = None


@dataclass(frozen=True)
class Gate:
    passed: bool
    failures: tuple[str, ...]


def load_cases(path: Path) -> GoldenSet:
    try:
        raw: object = yaml.safe_load(path.read_text(encoding="utf-8"))
        return GoldenSet.model_validate(raw)
    except (OSError, yaml.YAMLError, ValidationError) as exc:
        raise SetupError(f"cannot load cases from {path}: {exc}") from exc


def has_fixtures(directory: Path) -> bool:
    return directory.is_dir() and any(directory.glob("*.json"))


def make_engine(live: bool) -> Engine:
    """Build the real engine. Imported lazily so the harness loads without the classifier modules."""
    from classifier.engine import build_engine
    from classifier.jev import FileCache, FixtureJev, HttpJevClient

    if live:
        from classifier.settings import get_settings

        settings = get_settings()
        if not settings.ai_gateway_api_key.get_secret_value():
            raise SetupError("AI_GATEWAY_API_KEY is not set; --live needs it")
        return build_engine(HttpJevClient(settings, cache=FileCache(CACHE_DIR)))

    if not has_fixtures(FIXTURES_DIR):
        raise SetupError(f"no recorded answers in {FIXTURES_DIR}; run `make eval-live` once to record them")
    try:
        jev = FixtureJev.from_dir(FIXTURES_DIR)
    except ValueError as exc:  # a corrupt or duplicate recording; re-record rather than guess
        raise SetupError(str(exc)) from exc
    return build_engine(jev)


def record(case: EvalCase, run: EngineRun) -> None:
    """Save the answers Jev gave for this case so later runs and the sweep replay them for free."""
    from classifier.engine import jev_state
    from classifier.jev import record_fixture

    record_fixture(FIXTURES_DIR, jev_state(case.input), run.jev)


def run_cases(
    cases: Sequence[EvalCase],
    engine: Engine,
    on_run: Callable[[EvalCase, EngineRun], None] | None = None,
) -> list[CaseResult]:
    results: list[CaseResult] = []
    for case in cases:
        try:
            run = engine.run(case.input)
        except DomainError as exc:
            results.append(CaseResult(case, None, f"{exc.code}: {exc.message}"))
            continue
        if on_run is not None:
            on_run(case, run)
        results.append(CaseResult(case, run))
    return results


def check_gate(metrics: Metrics, min_recall: float, errors: int) -> Gate:
    """Fail on any missed recall target. A ratio of None (no such cases in the set) is not gated."""
    failures: list[str] = []
    if metrics.positive_recall is not None and metrics.positive_recall < min_recall:
        failures.append(f"positive_recall {metrics.positive_recall:.3f} < {min_recall:.3f}")
    if metrics.prohibited_recall is not None and metrics.prohibited_recall < 1.0:
        failures.append(f"prohibited_recall {metrics.prohibited_recall:.3f} < 1.000")
    if errors:
        failures.append(f"{errors} case(s) errored")
    return Gate(passed=not failures, failures=tuple(failures))


def _fmt(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _status(result: CaseResult) -> str:
    if result.run is None:
        return "ERR"
    predicted = result.run.decision.outcome
    if predicted == result.case.expected_outcome:
        return "ok"
    if is_false_negative(result.case.expected_outcome, predicted):
        return "MISS"  # the dangerous error: obligations lifted from a positive case
    return "x"


def format_table(results: Sequence[CaseResult]) -> str:
    header = f"{'case':<36} {'expected':<21} {'predicted':<21} {'ok':<4} {'unc':>3} {'cost$':>9} {'ms':>7}"
    lines = [header, "-" * len(header)]
    for r in results:
        name = r.case.id + (" ~" if r.case.borderline else "")
        if r.run is None:
            lines.append(f"{name:<36} {r.case.expected_outcome:<21} {'-':<21} {'ERR':<4}  {r.error}")
            continue
        d = r.run.decision
        lines.append(
            f"{name:<36} {r.case.expected_outcome:<21} {d.outcome:<21} {_status(r):<4} "
            f"{len(d.uncertain):>3} {r.run.jev.cost_usd:>9.5f} {r.run.jev.latency_ms:>7}"
        )
    lines.append("~ = borderline label; MISS = positive case predicted as not high-risk or out of scope")
    return "\n".join(lines)


def format_summary(metrics: Metrics, stats: RunStats, gate: Gate, min_recall: float) -> str:
    lines = [
        "",
        f"cases                   {metrics.n} ({metrics.positives} positive)",
        f"positive_recall         {_fmt(metrics.positive_recall)}  (abstention counts as caught; "
        f"gate >= {min_recall:.2f})",
        f"strict_positive_recall  {_fmt(metrics.strict_positive_recall)}",
        f"prohibited_recall       {_fmt(metrics.prohibited_recall)}  (gate = 1.00)",
        f"strict_prohibited_rec.  {_fmt(metrics.strict_prohibited_recall)}",
        f"positive_precision      {_fmt(metrics.positive_precision)}",
        f"exact_accuracy          {_fmt(metrics.exact_accuracy)}",
        f"abstention_rate         {_fmt(metrics.abstention_rate)}",
        f"citation_hit_rate       {_fmt(metrics.citation_hit_rate)}",
        f"cost                    ${stats.total_cost_usd:.5f} total, ${stats.mean_cost_usd:.5f} per case",
        f"latency                 p50 {stats.p50_latency_ms:.0f} ms, p95 {stats.p95_latency_ms:.0f} ms, "
        f"mean {stats.mean_latency_ms:.0f} ms ({stats.cached}/{stats.n} cached)",
    ]
    for fn in metrics.false_negatives:
        lines.append(
            f"FALSE NEGATIVE          {fn.case_id}: expected {fn.expected}, predicted {fn.predicted}"
        )
    for miss in metrics.citation_misses:
        lines.append(f"citation miss           {miss.case_id}: missing {', '.join(miss.missing)}")
    lines.append("GATE PASSED" if gate.passed else "GATE FAILED: " + "; ".join(gate.failures))
    return "\n".join(lines)


def build_report(
    golden: GoldenSet,
    results: Sequence[CaseResult],
    metrics: Metrics,
    stats: RunStats,
    gate: Gate,
    *,
    mode: str,
    min_recall: float,
) -> dict[str, object]:
    runs = [r.run for r in results if r.run is not None]
    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "mode": mode,
        "cases_version": golden.version,
        "labelled_by": golden.labelled_by,
        "policy_versions": sorted({r.decision.policy_version for r in runs}),
        "corpus_versions": sorted({r.corpus_version for r in runs}),
        "questions_versions": sorted({r.questions_version for r in runs}),
        "gate": {"passed": gate.passed, "failures": list(gate.failures), "min_recall": min_recall},
        "metrics": asdict(metrics),
        "cost_latency": asdict(stats),
        "cases": [
            {
                "id": r.case.id,
                "expected": r.case.expected_outcome.value,
                "predicted": r.run.decision.outcome.value if r.run else None,
                "status": _status(r),
                "borderline": r.case.borderline,
                "uncertain": list(r.run.decision.uncertain) if r.run else [],
                "cost_usd": r.run.jev.cost_usd if r.run else None,
                "latency_ms": r.run.jev.latency_ms if r.run else None,
                "error": r.error,
            }
            for r in results
        ],
    }


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m evals.run_eval", description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="call Jev and record fixtures")
    mode.add_argument("--fixture", action="store_true", help="replay recorded answers (default)")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--min-recall", type=float, default=DEFAULT_MIN_RECALL)
    parser.add_argument("--json", type=Path, default=DEFAULT_JSON)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    live: bool = args.live
    try:
        golden = load_cases(args.cases)
        engine = make_engine(live)
    except SetupError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    results = run_cases(golden.cases, engine, on_run=record if live else None)
    pairs = [(r.case, r.run.decision) for r in results if r.run is not None]
    metrics = compute_metrics(pairs)
    stats = run_stats([r.run for r in results if r.run is not None])
    errors = sum(1 for r in results if r.run is None)
    gate = check_gate(metrics, args.min_recall, errors)

    print(f"golden set {golden.version}: {golden.labelled_by}")
    print(format_table(results))
    print(format_summary(metrics, stats, gate, args.min_recall))

    report = build_report(
        golden, results, metrics, stats, gate, mode="live" if live else "fixture", min_recall=args.min_recall
    )
    json_path: Path = args.json
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {json_path}")
    return 0 if gate.passed else 1


if __name__ == "__main__":
    sys.exit(main())
