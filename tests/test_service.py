from __future__ import annotations

import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from pydantic import ValidationError

from classifier.service import Service
from classifier.types import (
    ApprovalIn,
    BudgetExceeded,
    Classification,
    ClassificationStatus,
    Conflict,
    EngineRun,
    Forbidden,
    NotFound,
    Outcome,
    ReviewIn,
    UpstreamError,
    UseCaseIn,
)

from .conftest import (
    ANA,
    BEN,
    BOT,
    CLEO,
    DEV,
    OTHER,
    USE_CASE,
    FakeClock,
    FakeEngine,
    make_run,
    make_settings,
)

CONFIRM = ReviewIn(action="confirm")


def override(outcome: Outcome, reason: str = "the facts say otherwise") -> ReviewIn:
    return ReviewIn(action="override", outcome=outcome, reason=reason)


def classify(service: Service, engine: FakeEngine, outcome: Outcome) -> Classification:
    engine.outcome = outcome
    return service.create_use_case(ANA, USE_CASE)[1]


def pending_downgrade(service: Service, engine: FakeEngine) -> Classification:
    c = classify(service, engine, Outcome.HIGH_RISK)
    return service.review(ANA, c.id, override(Outcome.NOT_HIGH_RISK))


def count(conn: sqlite3.Connection, table: str) -> int:
    return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


# ------------------------------------------------------------------ create and read


def test_create_starts_proposed_with_the_agent_outcome(service: Service, engine: FakeEngine) -> None:
    uc, c = service.create_use_case(ANA, USE_CASE)
    assert uc.version == 1
    assert uc.input == USE_CASE
    assert c.status is ClassificationStatus.PROPOSED
    assert c.run.decision.outcome is Outcome.HIGH_RISK
    assert c.final_outcome is None
    assert c.use_case_id == uc.id
    assert c.use_case_version == 1
    assert service.get_use_case(ANA, uc.id) == uc
    assert service.list_use_cases(CLEO) == [uc]
    assert service.list_classifications(CLEO, uc.id) == [c]


def test_agent_with_assessor_role_may_create_and_classify(service: Service) -> None:
    _, c = service.create_use_case(BOT, USE_CASE)
    assert c.created_by == "bot"


def test_create_needs_assessor_role(service: Service, engine: FakeEngine) -> None:
    with pytest.raises(Forbidden):
        service.create_use_case(CLEO, USE_CASE)
    assert engine.calls == 0


def test_new_version_needs_assessor_role(service: Service) -> None:
    uc, _ = service.create_use_case(ANA, USE_CASE)
    with pytest.raises(Forbidden):
        service.new_version(BEN, uc.id, USE_CASE)


def test_principal_without_roles_cannot_read(service: Service) -> None:
    from .conftest import principal

    with pytest.raises(Forbidden):
        service.list_use_cases(principal("nobody", roles=frozenset()))


def test_get_unknown_version_is_not_found(service: Service) -> None:
    uc, _ = service.create_use_case(ANA, USE_CASE)
    with pytest.raises(NotFound):
        service.get_use_case(ANA, uc.id, 7)


# ------------------------------------------------------------------ tenant isolation


def test_other_tenant_sees_nothing(service: Service) -> None:
    uc, c = service.create_use_case(ANA, USE_CASE)
    with pytest.raises(NotFound):
        service.get_use_case(OTHER, uc.id)
    with pytest.raises(NotFound):
        service.get_classification(OTHER, c.id)
    with pytest.raises(NotFound):
        service.list_classifications(OTHER, uc.id)
    with pytest.raises(NotFound):
        service.review(OTHER, c.id, CONFIRM)
    with pytest.raises(NotFound):
        service.new_version(OTHER, uc.id, USE_CASE)
    assert service.list_use_cases(OTHER) == []
    assert service.audit_events(OTHER) == []
    assert service.stats(OTHER).classifications == 0


def test_other_tenant_cannot_approve(service: Service, engine: FakeEngine) -> None:
    c = pending_downgrade(service, engine)
    with pytest.raises(NotFound):
        service.approve(OTHER, c.id, ApprovalIn(approve=True))


# ------------------------------------------------------------------ review


def test_confirm_of_high_risk_is_final(service: Service, engine: FakeEngine) -> None:
    c = classify(service, engine, Outcome.HIGH_RISK)
    r = service.review(ANA, c.id, CONFIRM)
    assert r.status is ClassificationStatus.FINAL
    assert r.final_outcome is Outcome.HIGH_RISK
    assert [(x.reviewer_id, x.action, x.outcome) for x in r.reviews] == [
        ("ana", "confirm", Outcome.HIGH_RISK)
    ]


def test_approver_may_review(service: Service, engine: FakeEngine) -> None:
    c = classify(service, engine, Outcome.PROHIBITED)
    assert service.review(BEN, c.id, CONFIRM).status is ClassificationStatus.FINAL


def test_confirm_of_a_downgrade_outcome_needs_approval(service: Service, engine: FakeEngine) -> None:
    c = classify(service, engine, Outcome.NOT_HIGH_RISK)
    r = service.review(ANA, c.id, CONFIRM)
    assert r.status is ClassificationStatus.PENDING_APPROVAL
    assert r.final_outcome is None


def test_needs_legal_review_cannot_be_confirmed(service: Service, engine: FakeEngine) -> None:
    c = classify(service, engine, Outcome.NEEDS_LEGAL_REVIEW)
    with pytest.raises(Conflict, match="use override"):
        service.review(ANA, c.id, CONFIRM)


def test_override_to_needs_legal_review_is_refused(service: Service, engine: FakeEngine) -> None:
    c = classify(service, engine, Outcome.HIGH_RISK)
    with pytest.raises(Conflict):
        service.review(ANA, c.id, override(Outcome.NEEDS_LEGAL_REVIEW))


def test_override_to_the_agents_own_outcome_is_refused(service: Service, engine: FakeEngine) -> None:
    c = classify(service, engine, Outcome.HIGH_RISK)
    with pytest.raises(Conflict, match="use confirm"):
        service.review(ANA, c.id, override(Outcome.HIGH_RISK))


def test_override_needs_a_reason() -> None:
    with pytest.raises(ValidationError):
        ReviewIn(action="override", outcome=Outcome.HIGH_RISK, reason="  ")
    with pytest.raises(ValidationError):
        ReviewIn(action="override", reason="no outcome")


def test_upgrade_override_goes_straight_to_final(service: Service, engine: FakeEngine) -> None:
    c = classify(service, engine, Outcome.NEEDS_LEGAL_REVIEW)
    r = service.review(ANA, c.id, override(Outcome.HIGH_RISK))
    assert r.status is ClassificationStatus.FINAL
    assert r.final_outcome is Outcome.HIGH_RISK


def test_downgrade_override_waits_for_approval(service: Service, engine: FakeEngine) -> None:
    c = pending_downgrade(service, engine)
    assert c.status is ClassificationStatus.PENDING_APPROVAL
    assert c.final_outcome is None


def test_lower_rank_override_needs_approval_even_if_not_a_downgrade_outcome(
    service: Service, engine: FakeEngine
) -> None:
    c = classify(service, engine, Outcome.PROHIBITED)
    r = service.review(ANA, c.id, override(Outcome.HIGH_RISK))
    assert r.status is ClassificationStatus.PENDING_APPROVAL


def test_agent_cannot_review(service: Service, engine: FakeEngine) -> None:
    c = classify(service, engine, Outcome.HIGH_RISK)
    with pytest.raises(Forbidden):
        service.review(BOT, c.id, CONFIRM)


def test_auditor_cannot_review(service: Service, engine: FakeEngine) -> None:
    c = classify(service, engine, Outcome.HIGH_RISK)
    with pytest.raises(Forbidden):
        service.review(CLEO, c.id, CONFIRM)


def test_review_of_a_final_classification_is_a_conflict(service: Service, engine: FakeEngine) -> None:
    c = classify(service, engine, Outcome.HIGH_RISK)
    service.review(ANA, c.id, CONFIRM)
    with pytest.raises(Conflict):
        service.review(BEN, c.id, CONFIRM)


def test_review_while_pending_approval_is_a_conflict(service: Service, engine: FakeEngine) -> None:
    c = pending_downgrade(service, engine)
    with pytest.raises(Conflict):
        service.review(BEN, c.id, CONFIRM)


def test_review_of_unknown_classification_is_not_found(service: Service) -> None:
    with pytest.raises(NotFound):
        service.review(ANA, "cls_missing", CONFIRM)


# ------------------------------------------------------------------ approval (four-eyes)


def test_second_person_approves_a_downgrade(service: Service, engine: FakeEngine) -> None:
    c = pending_downgrade(service, engine)
    a = service.approve(BEN, c.id, ApprovalIn(approve=True))
    assert a.status is ClassificationStatus.FINAL
    assert a.final_outcome is Outcome.NOT_HIGH_RISK
    assert [(x.approver_id, x.approve) for x in a.approvals] == [("ben", True)]


def test_reviewer_cannot_approve_own_review(service: Service, engine: FakeEngine) -> None:
    c = classify(service, engine, Outcome.HIGH_RISK)
    service.review(BEN, c.id, override(Outcome.OUT_OF_SCOPE))
    with pytest.raises(Forbidden, match="four-eyes"):
        service.approve(BEN, c.id, ApprovalIn(approve=True))
    assert service.approve(DEV, c.id, ApprovalIn(approve=True)).final_outcome is Outcome.OUT_OF_SCOPE


def test_agent_cannot_approve(service: Service, engine: FakeEngine) -> None:
    c = pending_downgrade(service, engine)
    with pytest.raises(Forbidden):
        service.approve(BOT, c.id, ApprovalIn(approve=True))


def test_assessor_cannot_approve(service: Service, engine: FakeEngine) -> None:
    c = pending_downgrade(service, engine)
    with pytest.raises(Forbidden):
        service.approve(ANA, c.id, ApprovalIn(approve=True))


def test_approve_on_proposed_is_a_conflict(service: Service, engine: FakeEngine) -> None:
    c = classify(service, engine, Outcome.HIGH_RISK)
    with pytest.raises(Conflict):
        service.approve(BEN, c.id, ApprovalIn(approve=True))


def test_rejection_returns_to_proposed_for_re_review(service: Service, engine: FakeEngine) -> None:
    c = pending_downgrade(service, engine)
    r = service.approve(BEN, c.id, ApprovalIn(approve=False, reason="Annex III 4(a) applies"))
    assert r.status is ClassificationStatus.PROPOSED
    assert r.final_outcome is None
    again = service.review(ANA, c.id, CONFIRM)
    assert again.status is ClassificationStatus.FINAL
    assert again.final_outcome is Outcome.HIGH_RISK
    assert len(again.reviews) == 2


def test_rejection_needs_a_reason(service: Service, engine: FakeEngine) -> None:
    c = pending_downgrade(service, engine)
    with pytest.raises(Conflict):
        service.approve(BEN, c.id, ApprovalIn(approve=False, reason=" "))


def test_four_eyes_uses_the_latest_review(service: Service, engine: FakeEngine) -> None:
    c = pending_downgrade(service, engine)  # reviewed by ana
    service.approve(BEN, c.id, ApprovalIn(approve=False, reason="check again"))
    service.review(DEV, c.id, override(Outcome.NOT_HIGH_RISK))  # now reviewed by dev
    with pytest.raises(Forbidden):
        service.approve(DEV, c.id, ApprovalIn(approve=True))
    assert service.approve(BEN, c.id, ApprovalIn(approve=True)).status is ClassificationStatus.FINAL


# ------------------------------------------------------------------ versions


def test_new_version_supersedes_open_classifications_and_keeps_final_ones(
    service: Service, engine: FakeEngine
) -> None:
    uc, final = service.create_use_case(ANA, USE_CASE)
    service.review(ANA, final.id, CONFIRM)
    _, pending = service.new_version(ANA, uc.id, USE_CASE)
    service.review(ANA, pending.id, override(Outcome.NOT_HIGH_RISK))
    _, proposed = service.new_version(ANA, uc.id, USE_CASE)
    uc4, latest = service.new_version(ANA, uc.id, USE_CASE)

    assert uc4.version == 4
    assert latest.use_case_version == 4
    by_id = {c.id: c for c in service.list_classifications(ANA, uc.id)}
    assert by_id[final.id].status is ClassificationStatus.FINAL
    assert by_id[final.id].use_case_version == 1
    assert by_id[pending.id].status is ClassificationStatus.SUPERSEDED
    assert by_id[proposed.id].status is ClassificationStatus.SUPERSEDED
    assert by_id[latest.id].status is ClassificationStatus.PROPOSED
    assert service.get_use_case(ANA, uc.id).version == 4
    assert service.get_use_case(ANA, uc.id, 1).version == 1
    assert [u.version for u in service.list_use_cases(ANA)] == [4]


def test_superseded_classification_cannot_be_reviewed(service: Service) -> None:
    uc, c = service.create_use_case(ANA, USE_CASE)
    service.new_version(ANA, uc.id, USE_CASE)
    with pytest.raises(Conflict):
        service.review(ANA, c.id, CONFIRM)


def test_new_version_of_unknown_use_case_spends_nothing(service: Service, engine: FakeEngine) -> None:
    with pytest.raises(NotFound):
        service.new_version(ANA, "uc_missing", USE_CASE)
    assert engine.calls == 0


# ------------------------------------------------------------------ budget


def test_global_daily_cap_is_checked_before_the_engine(
    conn: sqlite3.Connection, engine: FakeEngine, clock: FakeClock
) -> None:
    service = Service(conn, engine, clock, make_settings(cost_cap_usd_per_day=0.05))
    engine.cost = engine.estimate = 0.02
    service.create_use_case(ANA, USE_CASE)
    service.create_use_case(OTHER, USE_CASE)  # the cap is global: other tenants count too
    with pytest.raises(BudgetExceeded, match="daily cost cap reached"):
        service.create_use_case(ANA, USE_CASE)
    assert engine.calls == 2


def test_global_cap_resets_at_utc_midnight(
    conn: sqlite3.Connection, engine: FakeEngine, clock: FakeClock
) -> None:
    service = Service(conn, engine, clock, make_settings(cost_cap_usd_per_day=0.03))
    engine.cost = engine.estimate = 0.02
    service.create_use_case(ANA, USE_CASE)
    with pytest.raises(BudgetExceeded):
        service.create_use_case(ANA, USE_CASE)
    clock.advance(days=1)
    service.create_use_case(ANA, USE_CASE)


class GatedEngine(FakeEngine):
    """Holds every run until the gate opens, so several runs are in flight at once."""

    def __init__(self) -> None:
        super().__init__(estimate=0.04)
        self.gate = threading.Event()
        self.started = threading.Semaphore(0)

    def run(self, use_case: UseCaseIn) -> EngineRun:
        self.started.release()
        assert self.gate.wait(5)
        return make_run(cost=self.estimate)


def test_runs_in_flight_count_against_the_cap(conn: sqlite3.Connection, clock: FakeClock) -> None:
    engine = GatedEngine()
    service = Service(conn, engine, clock, make_settings(cost_cap_usd_per_day=0.1))
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(service.create_use_case, ANA, USE_CASE) for _ in range(2)]
        assert engine.started.acquire(timeout=5)
        assert engine.started.acquire(timeout=5)
        with pytest.raises(BudgetExceeded):  # 0.04 + 0.04 in flight + 0.04 > 0.1
            service.create_use_case(ANA, USE_CASE)
        engine.gate.set()
        results = [f.result(timeout=5) for f in futures]
    assert {c.status for _, c in results} == {ClassificationStatus.PROPOSED}
    assert service.stats(ANA).cost_usd_today == pytest.approx(0.08)


def test_demo_sandbox_has_a_daily_classification_cap(
    conn: sqlite3.Connection, engine: FakeEngine, clock: FakeClock
) -> None:
    service = Service(
        conn,
        engine,
        clock,
        make_settings(demo=True, cost_cap_usd_per_day=10, sandbox_classifications_per_day=2),
    )
    uc, _ = service.create_use_case(ANA, USE_CASE)
    service.new_version(ANA, uc.id, USE_CASE)
    with pytest.raises(BudgetExceeded):
        service.new_version(ANA, uc.id, USE_CASE)
    service.create_use_case(OTHER, USE_CASE)  # another sandbox has its own allowance


def test_failed_engine_run_persists_nothing(
    service: Service, engine: FakeEngine, conn: sqlite3.Connection
) -> None:
    engine.error = UpstreamError("jev is down")
    with pytest.raises(UpstreamError, match="jev is down"):
        service.create_use_case(ANA, USE_CASE)
    engine.error = BudgetExceeded("rate limited")
    with pytest.raises(BudgetExceeded, match="rate limited"):
        service.create_use_case(ANA, USE_CASE)
    for table in ("use_case", "classification", "audit_event"):
        assert count(conn, table) == 0
    engine.error = None
    service.create_use_case(ANA, USE_CASE)  # reservations were released


def test_failed_new_version_keeps_the_old_classification_open(service: Service, engine: FakeEngine) -> None:
    uc, c = service.create_use_case(ANA, USE_CASE)
    engine.error = UpstreamError("timeout")
    with pytest.raises(UpstreamError):
        service.new_version(ANA, uc.id, USE_CASE)
    assert service.get_classification(ANA, c.id).status is ClassificationStatus.PROPOSED
    assert service.get_use_case(ANA, uc.id).version == 1


# ------------------------------------------------------------------ audit through the service


def test_every_write_appends_exactly_one_event(service: Service, engine: FakeEngine) -> None:
    uc, c = service.create_use_case(ANA, USE_CASE)
    service.review(ANA, c.id, override(Outcome.NOT_HIGH_RISK))
    service.approve(BEN, c.id, ApprovalIn(approve=False, reason="no"))
    service.review(ANA, c.id, override(Outcome.OUT_OF_SCOPE))
    service.approve(BEN, c.id, ApprovalIn(approve=True))
    _, c2 = service.new_version(ANA, uc.id, USE_CASE)
    events = service.audit_events(CLEO)
    assert [e.action for e in events] == [
        "use_case.created",
        "classification.created",
        "classification.reviewed",
        "classification.rejected",
        "classification.reviewed",
        "classification.approved",
        "use_case.versioned",
        "classification.created",
    ]
    assert events[1].payload["agent_outcome"] == "high_risk"
    assert events[1].payload["cost_usd"] == 0.01
    assert events[-1].payload["use_case_version"] == 2
    assert events[-1].entity_id == c2.id
    assert all("description" not in e.payload for e in events)
    assert service.verify_audit(CLEO).ok
    assert service.verify_audit(CLEO).events_checked == 8


def test_failed_rule_writes_no_event(service: Service, engine: FakeEngine) -> None:
    c = classify(service, engine, Outcome.NEEDS_LEGAL_REVIEW)
    before = len(service.audit_events(ANA))
    with pytest.raises(Conflict):
        service.review(ANA, c.id, CONFIRM)
    assert len(service.audit_events(ANA)) == before


# ------------------------------------------------------------------ stats


def test_stats_on_a_known_dataset(conn: sqlite3.Connection, engine: FakeEngine, clock: FakeClock) -> None:
    service = Service(conn, engine, clock, make_settings(cost_cap_usd_per_day=5.0))
    # yesterday: one cached high-risk run that does not count towards today's cost
    engine.cached, engine.cost, engine.latency_ms = True, 0.0, 5
    c_yesterday = classify(service, engine, Outcome.HIGH_RISK)
    clock.advance(days=1)
    engine.cached, engine.cost = False, 0.1
    latencies = [100, 200, 300, 400]
    outcomes = [
        Outcome.HIGH_RISK,
        Outcome.NEEDS_LEGAL_REVIEW,
        Outcome.NEEDS_LEGAL_REVIEW,
        Outcome.NOT_HIGH_RISK,
    ]
    made: list[Classification] = []
    for latency, outcome in zip(latencies, outcomes, strict=True):
        engine.latency_ms = latency
        made.append(classify(service, engine, outcome))
    service.review(ANA, c_yesterday.id, CONFIRM)  # confirm
    service.review(ANA, made[1].id, override(Outcome.HIGH_RISK))  # override of NLR, final
    service.review(ANA, made[2].id, override(Outcome.NOT_HIGH_RISK))  # override of NLR, pending
    service.review(ANA, made[3].id, CONFIRM)  # confirm downgrade, pending
    service.stats(OTHER)  # other tenant: empty, no division by zero

    s = service.stats(CLEO)
    assert s.classifications == 5
    assert s.by_outcome == {"high_risk": 2, "needs_legal_review": 2, "not_high_risk": 1}
    assert s.abstention_rate == pytest.approx(0.4)
    assert s.reviewed == 4
    assert s.override_rate == pytest.approx(0.5)
    assert s.overrides_by_outcome == {"needs_legal_review": 2}
    assert s.downgrades_pending == 2
    assert s.cost_usd_today == pytest.approx(0.4)
    assert s.cost_cap_usd_per_day == 5.0
    assert s.cache_hit_rate == pytest.approx(0.2)
    assert s.latency_ms_p50 == 200  # nearest rank: ceil(0.5 * 4) = 2nd of [100, 200, 300, 400]
    assert s.latency_ms_p95 == 400


def test_stats_of_an_empty_tenant_are_zero(service: Service) -> None:
    s = service.stats(OTHER)
    assert (s.classifications, s.abstention_rate, s.override_rate, s.cache_hit_rate) == (0, 0, 0, 0)
    assert (s.latency_ms_p50, s.latency_ms_p95) == (0, 0)
