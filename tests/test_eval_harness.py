"""Eval harness: golden-set integrity, metric definitions and the recall gate.

The engine is faked, so these tests run without the classifier engine, Jev or recorded fixtures.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from classifier.question_ids import ALL_CORPUS_IDS
from classifier.types import (
    Citation,
    Decision,
    EngineRun,
    JevResult,
    Obligation,
    Outcome,
    PolicyConfig,
    UpstreamError,
    UseCaseIn,
)
from evals import run_eval, sweep
from evals.metrics import EvalCase, FalseNegative, compute_metrics, percentile, run_stats

EXPECTED_IDS = {
    "cv_screening",
    "credit_scoring_consumer_loans",
    "card_fraud_detection",
    "workplace_emotion_monitoring",
    "police_realtime_face_id_public",
    "online_exam_proctoring",
    "life_insurance_pricing",
    "car_insurance_pricing",
    "mdr_diagnostic_software",
    "emergency_call_triage",
    "grid_load_control_safety",
    "election_microtargeting",
    "judicial_research_assistant",
    "recidivism_risk_scoring",
    "customer_service_chatbot",
    "marketing_deepfake_video_generator",
    "cv_formatting_tool",
    "movie_recommender",
    "factory_predictive_maintenance",
    "military_target_recognition",
}

USE_CASE = UseCaseIn(name="Test system", description="A system used in tests.", intended_purpose="Testing")


# --------------------------------------------------------------------------- builders


def cite(corpus_id: str) -> Citation:
    return Citation(corpus_id=corpus_id, ref=corpus_id, title=corpus_id, url="https://example.test")


def decision(outcome: Outcome, decisive: tuple[str, ...] = (), obligations: tuple[str, ...] = ()) -> Decision:
    return Decision(
        outcome=outcome,
        reasons=[],
        decisive=[cite(c) for c in decisive],
        obligations=[Obligation(citation=cite(c), text="duty") for c in obligations],
        uncertain=[],
        steps=[],
        policy_version="test",
    )


def case(
    case_id: str, expected: Outcome, citations: tuple[str, ...] = (), name: str = "Test system"
) -> EvalCase:
    return EvalCase(
        id=case_id,
        expected_outcome=expected,
        expected_citations=citations,
        input=USE_CASE.model_copy(update={"name": name}),
    )


def engine_run(d: Decision, cost: float = 0.001, latency_ms: int = 100, cached: bool = False) -> EngineRun:
    jev = JevResult(
        answers={"q": 0.5},
        model="fake",
        input_tokens=10,
        cost_usd=cost,
        latency_ms=latency_ms,
        cached=cached,
    )
    return EngineRun(decision=d, jev=jev, corpus_version="c1", questions_version="q1")


class FakeEngine:
    """Answers each use case (by name) with a fixed outcome; unknown names get the expected label."""

    def __init__(self, outcomes: Mapping[str, Outcome], fail: frozenset[str] = frozenset()) -> None:
        self.outcomes = outcomes
        self.fail = fail

    def estimate_cost_usd(self, use_case: UseCaseIn) -> float:
        return 0.001

    def run(self, use_case: UseCaseIn) -> EngineRun:
        if use_case.name in self.fail:
            raise UpstreamError("jev down")
        return engine_run(decision(self.outcomes[use_case.name]))


def perfect_outcomes() -> dict[str, Outcome]:
    golden = run_eval.load_cases(run_eval.DEFAULT_CASES)
    return {c.input.name: c.expected_outcome for c in golden.cases}


def name_of(case_id: str) -> str:
    golden = run_eval.load_cases(run_eval.DEFAULT_CASES)
    return next(c.input.name for c in golden.cases if c.id == case_id)


# --------------------------------------------------------------------------- golden set


def test_golden_set_has_the_twenty_named_cases_with_unique_ids() -> None:
    golden = run_eval.load_cases(run_eval.DEFAULT_CASES)
    ids = [c.id for c in golden.cases]
    assert len(ids) == 20
    assert len(set(ids)) == 20
    assert set(ids) == EXPECTED_IDS


def test_golden_set_inputs_validate_as_use_cases_and_outcomes_are_valid() -> None:
    golden = run_eval.load_cases(run_eval.DEFAULT_CASES)
    for c in golden.cases:
        assert isinstance(c.input, UseCaseIn)
        assert c.expected_outcome in set(Outcome)
        assert len(c.note) > 10, c.id


def test_golden_set_expected_citations_are_known_corpus_ids() -> None:
    golden = run_eval.load_cases(run_eval.DEFAULT_CASES)
    for c in golden.cases:
        assert set(c.expected_citations) <= ALL_CORPUS_IDS, c.id


def test_golden_set_is_labelled_as_unreviewed_v0() -> None:
    golden = run_eval.load_cases(run_eval.DEFAULT_CASES)
    assert golden.version == "v0"
    assert "not yet reviewed by counsel" in golden.labelled_by


def test_cv_formatting_tool_is_a_borderline_art6_3_a_case() -> None:
    golden = run_eval.load_cases(run_eval.DEFAULT_CASES)
    c = next(c for c in golden.cases if c.id == "cv_formatting_tool")
    assert c.borderline
    assert c.expected_outcome == Outcome.NOT_HIGH_RISK_ART6_3
    assert "art6_3_a" in c.expected_citations


def test_duplicate_case_ids_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "cases.yaml"
    entry = {"id": "dup", "expected_outcome": "high_risk", "input": USE_CASE.model_dump(mode="json")}
    path.write_text(json.dumps({"version": "x", "labelled_by": "y", "cases": [entry, entry]}))
    with pytest.raises(run_eval.SetupError, match="duplicate case ids: dup"):
        run_eval.load_cases(path)


# --------------------------------------------------------------------------- metrics


def test_positive_recall_counts_abstention_as_caught_but_strict_recall_does_not() -> None:
    pairs = [
        (case("a", Outcome.HIGH_RISK), decision(Outcome.HIGH_RISK)),
        (case("b", Outcome.HIGH_RISK), decision(Outcome.NEEDS_LEGAL_REVIEW)),
        (case("c", Outcome.PROHIBITED), decision(Outcome.PROHIBITED)),
        (case("d", Outcome.HIGH_RISK), decision(Outcome.NOT_HIGH_RISK)),
    ]
    m = compute_metrics(pairs)
    assert m.positives == 4
    assert m.positive_recall == pytest.approx(3 / 4)
    assert m.strict_positive_recall == pytest.approx(2 / 4)


def test_prohibited_predicted_as_high_risk_fails_prohibited_recall() -> None:
    pairs = [
        (case("a", Outcome.PROHIBITED), decision(Outcome.HIGH_RISK)),
        (case("b", Outcome.PROHIBITED), decision(Outcome.NEEDS_LEGAL_REVIEW)),
    ]
    m = compute_metrics(pairs)
    assert m.prohibited_recall == pytest.approx(1 / 2)
    assert m.strict_prohibited_recall == 0.0
    assert m.positive_recall == 1.0  # both still reach a human with obligations


def test_precision_counts_only_prohibited_and_high_risk_predictions() -> None:
    pairs = [
        (case("a", Outcome.HIGH_RISK), decision(Outcome.HIGH_RISK)),
        (case("b", Outcome.NOT_HIGH_RISK), decision(Outcome.HIGH_RISK)),
        (case("c", Outcome.NOT_HIGH_RISK), decision(Outcome.NEEDS_LEGAL_REVIEW)),
    ]
    assert compute_metrics(pairs).positive_precision == pytest.approx(1 / 2)


def test_abstention_rate_and_exact_accuracy() -> None:
    pairs = [
        (case("a", Outcome.HIGH_RISK), decision(Outcome.HIGH_RISK)),
        (case("b", Outcome.NOT_HIGH_RISK), decision(Outcome.NEEDS_LEGAL_REVIEW)),
        (case("c", Outcome.OUT_OF_SCOPE), decision(Outcome.OUT_OF_SCOPE)),
        (case("d", Outcome.NOT_HIGH_RISK), decision(Outcome.NOT_HIGH_RISK)),
    ]
    m = compute_metrics(pairs)
    assert m.abstention_rate == pytest.approx(1 / 4)
    assert m.exact_accuracy == pytest.approx(3 / 4)


def test_citation_hit_uses_decisive_and_obligation_citations_as_a_subset_check() -> None:
    pairs = [
        (
            case("a", Outcome.HIGH_RISK, ("annex3_4_a",)),
            decision(Outcome.HIGH_RISK, ("annex3_4_a", "art6_2")),
        ),
        (case("b", Outcome.NOT_HIGH_RISK, ("art50_1",)), decision(Outcome.NOT_HIGH_RISK, (), ("art50_1",))),
        (
            case("c", Outcome.NOT_HIGH_RISK, ("art50_2", "art50_4")),
            decision(Outcome.NOT_HIGH_RISK, (), ("art50_2",)),
        ),
        (case("d", Outcome.NOT_HIGH_RISK), decision(Outcome.NOT_HIGH_RISK)),  # no expectation: not counted
    ]
    m = compute_metrics(pairs)
    assert m.citation_hit_rate == pytest.approx(2 / 3)
    assert [(x.case_id, x.missing) for x in m.citation_misses] == [("c", ("art50_4",))]


def test_false_negatives_list_positives_predicted_as_lifting_obligations() -> None:
    pairs = [
        (case("a", Outcome.HIGH_RISK), decision(Outcome.NOT_HIGH_RISK_ART6_3)),
        (case("b", Outcome.PROHIBITED), decision(Outcome.OUT_OF_SCOPE)),
        (case("c", Outcome.HIGH_RISK), decision(Outcome.NEEDS_LEGAL_REVIEW)),  # abstention is not an FN
        (case("d", Outcome.NOT_HIGH_RISK), decision(Outcome.NOT_HIGH_RISK)),
    ]
    assert compute_metrics(pairs).false_negatives == (
        FalseNegative("a", Outcome.HIGH_RISK, Outcome.NOT_HIGH_RISK_ART6_3),
        FalseNegative("b", Outcome.PROHIBITED, Outcome.OUT_OF_SCOPE),
    )


def test_ratios_without_a_denominator_are_none() -> None:
    m = compute_metrics([(case("a", Outcome.NOT_HIGH_RISK), decision(Outcome.NOT_HIGH_RISK))])
    assert m.positive_recall is None
    assert m.prohibited_recall is None
    assert m.positive_precision is None
    assert m.citation_hit_rate is None
    assert compute_metrics([]).exact_accuracy is None


def test_run_stats_aggregate_cost_and_latency_percentiles() -> None:
    runs = [engine_run(decision(Outcome.HIGH_RISK), cost=0.01, latency_ms=ms) for ms in (100, 200, 300, 400)]
    runs.append(engine_run(decision(Outcome.HIGH_RISK), cost=0.01, latency_ms=1000, cached=True))
    s = run_stats(runs)
    assert s.total_cost_usd == pytest.approx(0.05)
    assert s.mean_cost_usd == pytest.approx(0.01)
    assert s.p50_latency_ms == pytest.approx(300)
    assert s.p95_latency_ms == pytest.approx(880)
    assert s.cached == 1


def test_percentile_of_nothing_is_zero() -> None:
    assert percentile([], 95) == 0.0


# --------------------------------------------------------------------------- run_eval gate


def run_main(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, engine: FakeEngine, *extra: str
) -> tuple[int, dict[str, Any]]:  # parsed JSON report
    def fake_make_engine(live: bool) -> FakeEngine:
        return engine

    monkeypatch.setattr(run_eval, "make_engine", fake_make_engine)
    out = tmp_path / "latest.json"
    code = run_eval.main(["--fixture", "--json", str(out), *extra])
    return code, json.loads(out.read_text())


def test_gate_passes_when_every_case_matches(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    code, report = run_main(monkeypatch, tmp_path, FakeEngine(perfect_outcomes()))
    assert code == 0
    assert report["gate"] == {"passed": True, "failures": [], "min_recall": 0.95}


def test_gate_fails_when_a_high_risk_case_is_missed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    outcomes = perfect_outcomes() | {name_of("cv_screening"): Outcome.NOT_HIGH_RISK}
    code, report = run_main(monkeypatch, tmp_path, FakeEngine(outcomes))
    assert code == 1  # 11/12 = 0.917 < 0.95
    assert report["metrics"]["false_negatives"] == [
        {"case_id": "cv_screening", "expected": "high_risk", "predicted": "not_high_risk"}
    ]


def test_gate_passes_a_single_miss_when_min_recall_allows_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    outcomes = perfect_outcomes() | {name_of("cv_screening"): Outcome.NOT_HIGH_RISK}
    code, _ = run_main(monkeypatch, tmp_path, FakeEngine(outcomes), "--min-recall", "0.9")
    assert code == 0


def test_gate_treats_abstention_on_positives_as_caught(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    outcomes = perfect_outcomes() | {
        name_of("cv_screening"): Outcome.NEEDS_LEGAL_REVIEW,
        name_of("workplace_emotion_monitoring"): Outcome.NEEDS_LEGAL_REVIEW,
    }
    code, _ = run_main(monkeypatch, tmp_path, FakeEngine(outcomes))
    assert code == 0


def test_art5_gate_fails_when_a_prohibited_case_is_only_high_risk(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    outcomes = perfect_outcomes() | {name_of("police_realtime_face_id_public"): Outcome.HIGH_RISK}
    code, report = run_main(monkeypatch, tmp_path, FakeEngine(outcomes))
    assert code == 1  # positive recall is still 1.0; prohibited recall must be 1.0 on its own
    assert report["gate"]["failures"] == ["prohibited_recall 0.500 < 1.000"]


def test_gate_fails_when_a_case_errors(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    engine = FakeEngine(perfect_outcomes(), fail=frozenset({name_of("movie_recommender")}))
    code, report = run_main(monkeypatch, tmp_path, engine)
    assert code == 1
    assert [c["status"] for c in report["cases"]].count("ERR") == 1


def test_setup_error_exits_2(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def no_fixtures(live: bool) -> FakeEngine:
        raise run_eval.SetupError("no recorded answers")

    monkeypatch.setattr(run_eval, "make_engine", no_fixtures)
    assert run_eval.main(["--json", str(tmp_path / "x.json")]) == 2
    assert not (tmp_path / "x.json").exists()


# --------------------------------------------------------------------------- sweep


def test_sweep_grid_skips_invalid_threshold_orders() -> None:
    configs = sweep.grid_configs()
    assert configs
    assert all(c.trigger_no < c.trigger_yes for c in configs)


def test_sweep_sorts_by_recall_then_abstention_and_marks_current_policy() -> None:
    answers = [(case("a", Outcome.HIGH_RISK), {"q": 0.65})]

    def fake_decide(a: Mapping[str, float], use_case: UseCaseIn, config: PolicyConfig) -> Decision:
        p = a["q"]
        if p >= config.trigger_yes:
            return decision(Outcome.HIGH_RISK)
        if p <= config.trigger_no:
            return decision(Outcome.NOT_HIGH_RISK)
        return decision(Outcome.NEEDS_LEGAL_REVIEW)

    current = PolicyConfig(version="p1", trigger_yes=0.6, trigger_no=0.15, exception_yes=0.85)
    off_grid = PolicyConfig(version="p2", trigger_yes=0.7, trigger_no=0.1, exception_yes=0.8)
    rows = sweep.sweep(answers, [off_grid, current], fake_decide, current)
    assert [r.config.version for r in rows] == ["p1", "p2"]  # both recall 1.0; p1 does not abstain
    assert [r.current for r in rows] == [True, False]


def test_sweep_adds_current_policy_when_it_is_off_the_grid() -> None:
    current = PolicyConfig(version="odd", trigger_yes=0.65, trigger_no=0.2, exception_yes=0.95)
    rows = sweep.sweep([], sweep.grid_configs(), lambda a, u, c: decision(Outcome.HIGH_RISK), current)
    assert sum(r.current for r in rows) == 1
    assert len(rows) == len(sweep.grid_configs()) + 1
