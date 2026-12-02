"""The human-review workflow. Every rule lives here; REST and MCP adapters stay thin.

The agent proposes, a person decides: an agent principal may create and classify, never review or
approve. Outcomes that remove obligations need a second person (four-eyes) before they are final.
"""

from __future__ import annotations

import hashlib
import math
import sqlite3
import threading
from datetime import UTC, datetime, time
from typing import Literal

from . import audit
from .audit import AuditEvent, AuditVerification
from .db import from_iso, new_id, to_iso, transaction
from .ports import Clock, Engine
from .settings import Settings
from .types import (
    DOWNGRADE_OUTCOMES,
    FINAL_OUTCOMES,
    OUTCOME_RANK,
    ActorKind,
    Approval,
    ApprovalIn,
    BudgetExceeded,
    Classification,
    ClassificationStatus,
    Conflict,
    EngineRun,
    Forbidden,
    NotFound,
    Outcome,
    Principal,
    Review,
    ReviewIn,
    Role,
    Stats,
    UseCase,
    UseCaseIn,
)

_NON_FINAL = (ClassificationStatus.PROPOSED.value, ClassificationStatus.PENDING_APPROVAL.value)


def _nearest_rank(sorted_values: list[int], pct: float) -> int:
    if not sorted_values:
        return 0
    rank = max(1, math.ceil(pct / 100 * len(sorted_values)))
    return sorted_values[rank - 1]


def _ratio(part: int, whole: int) -> float:
    return part / whole if whole else 0.0


class Service:
    def __init__(self, conn: sqlite3.Connection, engine: Engine, clock: Clock, settings: Settings) -> None:
        self._conn = conn
        self._engine = engine
        self._clock = clock
        self._settings = settings
        # Cost and runs of engine calls in flight: counted against the budget so concurrent requests
        # cannot each pass the check and together overshoot the cap.
        self._lock = threading.Lock()
        self._reserved_usd = 0.0
        self._reserved_runs: dict[str, int] = {}

    # ------------------------------------------------------------------ permissions

    @staticmethod
    def _require_reader(p: Principal) -> None:
        if not p.roles:
            raise Forbidden("no role")

    @staticmethod
    def _require_assessor(p: Principal) -> None:
        if Role.ASSESSOR not in p.roles:
            raise Forbidden("creating and classifying use cases needs the assessor role")

    @staticmethod
    def _require_human(p: Principal, action: str) -> None:
        if p.kind is not ActorKind.HUMAN:
            raise Forbidden(f"an agent may not {action}; a person must decide")

    # ------------------------------------------------------------------ budget

    def _day_start(self) -> str:
        today = self._clock.now().astimezone(UTC).date()
        return to_iso(datetime.combine(today, time.min, tzinfo=UTC))

    def _reserve(self, p: Principal, data: UseCaseIn) -> float:
        estimate = self._engine.estimate_cost_usd(data)
        day_start = self._day_start()
        with self._lock, transaction(self._conn, write=False) as conn:
            spent: float = conn.execute(
                "SELECT COALESCE(SUM(cost_usd), 0) FROM classification WHERE created_at >= ?", (day_start,)
            ).fetchone()[0]
            if spent + self._reserved_usd + estimate > self._settings.cost_cap_usd_per_day:
                raise BudgetExceeded("daily cost cap reached")
            if self._settings.demo:
                runs: int = conn.execute(
                    "SELECT COUNT(*) FROM classification WHERE tenant_id = ? AND created_at >= ?",
                    (p.tenant_id, day_start),
                ).fetchone()[0]
                if (
                    runs + self._reserved_runs.get(p.tenant_id, 0)
                    >= self._settings.sandbox_classifications_per_day
                ):
                    raise BudgetExceeded("this sandbox has used its classifications for today")
            self._reserved_usd += estimate
            self._reserved_runs[p.tenant_id] = self._reserved_runs.get(p.tenant_id, 0) + 1
        return estimate

    def _release(self, p: Principal, estimate: float) -> None:
        with self._lock:
            self._reserved_usd = max(0.0, self._reserved_usd - estimate)
            left = self._reserved_runs.get(p.tenant_id, 0) - 1
            if left > 0:
                self._reserved_runs[p.tenant_id] = left
            else:
                self._reserved_runs.pop(p.tenant_id, None)

    def _run_engine(self, p: Principal, data: UseCaseIn) -> tuple[EngineRun, float]:
        """Check the budget, then run. Engine errors propagate unchanged and nothing is persisted."""
        estimate = self._reserve(p, data)
        try:
            return self._engine.run(data), estimate
        except BaseException:
            self._release(p, estimate)
            raise

    # ------------------------------------------------------------------ use cases

    def create_use_case(self, p: Principal, data: UseCaseIn) -> tuple[UseCase, Classification]:
        self._require_assessor(p)
        run, estimate = self._run_engine(p, data)
        try:
            use_case_id = new_id("uc")
            with transaction(self._conn) as conn:
                now = self._clock.now()
                self._insert_use_case(conn, p, use_case_id, 1, data, now)
                audit.append(
                    conn,
                    p,
                    "use_case.created",
                    "use_case",
                    use_case_id,
                    {"use_case_id": use_case_id, "version": 1, "input_sha256": self._input_hash(data)},
                    now,
                )
                cid = self._insert_classification(conn, p, use_case_id, 1, run, now)
            return self.get_use_case(p, use_case_id, 1), self.get_classification(p, cid)
        finally:
            self._release(p, estimate)

    def new_version(self, p: Principal, use_case_id: str, data: UseCaseIn) -> tuple[UseCase, Classification]:
        self._require_assessor(p)
        self.get_use_case(p, use_case_id)  # NotFound before spending anything
        run, estimate = self._run_engine(p, data)
        try:
            with transaction(self._conn) as conn:
                now = self._clock.now()
                version: int = (
                    conn.execute(
                        "SELECT MAX(version) FROM use_case WHERE tenant_id = ? AND id = ?",
                        (p.tenant_id, use_case_id),
                    ).fetchone()[0]
                    + 1
                )
                superseded = [
                    r["id"]
                    for r in conn.execute(
                        "SELECT id FROM classification WHERE tenant_id = ? AND use_case_id = ?"
                        " AND use_case_version < ? AND status IN (?, ?) ORDER BY created_at, rowid",
                        (p.tenant_id, use_case_id, version, *_NON_FINAL),
                    )
                ]
                conn.execute(
                    "UPDATE classification SET status = ? WHERE tenant_id = ? AND use_case_id = ?"
                    " AND use_case_version < ? AND status IN (?, ?)",
                    (ClassificationStatus.SUPERSEDED.value, p.tenant_id, use_case_id, version, *_NON_FINAL),
                )
                self._insert_use_case(conn, p, use_case_id, version, data, now)
                audit.append(
                    conn,
                    p,
                    "use_case.versioned",
                    "use_case",
                    use_case_id,
                    {
                        "use_case_id": use_case_id,
                        "version": version,
                        "input_sha256": self._input_hash(data),
                        "superseded_classification_ids": superseded,
                    },
                    now,
                )
                cid = self._insert_classification(conn, p, use_case_id, version, run, now)
            return self.get_use_case(p, use_case_id, version), self.get_classification(p, cid)
        finally:
            self._release(p, estimate)

    def get_use_case(self, p: Principal, use_case_id: str, version: int | None = None) -> UseCase:
        self._require_reader(p)
        with transaction(self._conn, write=False) as conn:
            if version is None:
                row = conn.execute(
                    "SELECT * FROM use_case WHERE tenant_id = ? AND id = ? ORDER BY version DESC LIMIT 1",
                    (p.tenant_id, use_case_id),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM use_case WHERE tenant_id = ? AND id = ? AND version = ?",
                    (p.tenant_id, use_case_id, version),
                ).fetchone()
        if row is None:
            raise NotFound("use case not found")
        return self._use_case(row)

    def list_use_cases(self, p: Principal) -> list[UseCase]:
        """Latest version of each use case, most recently changed first."""
        self._require_reader(p)
        with transaction(self._conn, write=False) as conn:
            rows = conn.execute(
                "SELECT u.* FROM use_case u WHERE u.tenant_id = ? AND u.version ="
                " (SELECT MAX(v.version) FROM use_case v WHERE v.tenant_id = u.tenant_id AND v.id = u.id)"
                " ORDER BY u.created_at DESC, u.id",
                (p.tenant_id,),
            ).fetchall()
        return [self._use_case(r) for r in rows]

    # ------------------------------------------------------------------ classifications

    def get_classification(self, p: Principal, classification_id: str) -> Classification:
        self._require_reader(p)
        with transaction(self._conn, write=False) as conn:
            return self._load_classification(conn, p.tenant_id, classification_id)

    def list_classifications(self, p: Principal, use_case_id: str) -> list[Classification]:
        self._require_reader(p)
        with transaction(self._conn, write=False) as conn:
            exists = conn.execute(
                "SELECT 1 FROM use_case WHERE tenant_id = ? AND id = ? LIMIT 1", (p.tenant_id, use_case_id)
            ).fetchone()
            if exists is None:
                raise NotFound("use case not found")
            ids = [
                r["id"]
                for r in conn.execute(
                    "SELECT id FROM classification WHERE tenant_id = ? AND use_case_id = ?"
                    " ORDER BY created_at, rowid",
                    (p.tenant_id, use_case_id),
                )
            ]
            return [self._load_classification(conn, p.tenant_id, cid) for cid in ids]

    def review(self, p: Principal, classification_id: str, data: ReviewIn) -> Classification:
        self._require_human(p, "review a classification")
        if not p.roles & {Role.ASSESSOR, Role.APPROVER}:
            raise Forbidden("reviewing needs the assessor or approver role")
        with transaction(self._conn) as conn:
            row = self._classification_row(conn, p.tenant_id, classification_id)
            if row["status"] != ClassificationStatus.PROPOSED.value:
                raise Conflict(f"only a proposed classification can be reviewed (it is {row['status']})")
            agent = Outcome(row["agent_outcome"])
            if data.action == "confirm":
                if agent is Outcome.NEEDS_LEGAL_REVIEW:
                    raise Conflict("a person must choose an outcome; use override")
                result = agent
            else:
                if data.outcome is None or data.outcome not in FINAL_OUTCOMES:
                    raise Conflict("an override must choose a final outcome, not needs_legal_review")
                if data.outcome is agent:
                    # Keeps the override rate honest: it measures real disagreement with the agent.
                    raise Conflict("the outcome matches the agent's; use confirm")
                result = data.outcome
            needs_approval = result in DOWNGRADE_OUTCOMES or OUTCOME_RANK[result] < OUTCOME_RANK[agent]
            status = ClassificationStatus.PENDING_APPROVAL if needs_approval else ClassificationStatus.FINAL
            now = self._clock.now()
            review_id = new_id("rev")
            conn.execute(
                "INSERT INTO review (id, tenant_id, classification_id, reviewer_id, action, outcome, reason,"
                " at) VALUES (?,?,?,?,?,?,?,?)",
                (
                    review_id,
                    p.tenant_id,
                    classification_id,
                    p.user_id,
                    data.action,
                    result.value,
                    data.reason.strip(),
                    to_iso(now),
                ),
            )
            conn.execute(
                "UPDATE classification SET status = ?, final_outcome = ? WHERE tenant_id = ? AND id = ?",
                (
                    status.value,
                    None if needs_approval else result.value,
                    p.tenant_id,
                    classification_id,
                ),
            )
            audit.append(
                conn,
                p,
                "classification.reviewed",
                "classification",
                classification_id,
                {
                    "classification_id": classification_id,
                    "review_id": review_id,
                    "action": data.action,
                    "agent_outcome": agent.value,
                    "outcome": result.value,
                    "status": status.value,
                    "reason": data.reason.strip(),
                },
                now,
            )
            return self._load_classification(conn, p.tenant_id, classification_id)

    def approve(self, p: Principal, classification_id: str, data: ApprovalIn) -> Classification:
        self._require_human(p, "approve a classification")
        if Role.APPROVER not in p.roles:
            raise Forbidden("approving needs the approver role")
        with transaction(self._conn) as conn:
            row = self._classification_row(conn, p.tenant_id, classification_id)
            if row["status"] != ClassificationStatus.PENDING_APPROVAL.value:
                raise Conflict(
                    f"only a classification pending approval can be approved (it is {row['status']})"
                )
            review = conn.execute(
                "SELECT reviewer_id, outcome FROM review WHERE tenant_id = ? AND classification_id = ?"
                " ORDER BY at DESC, rowid DESC LIMIT 1",
                (p.tenant_id, classification_id),
            ).fetchone()
            if review["reviewer_id"] == p.user_id:
                raise Forbidden("four-eyes: a second person must approve")
            reason = data.reason.strip()
            if not data.approve and not reason:
                raise Conflict("a rejection needs a reason")
            if data.approve:
                status, final_outcome = ClassificationStatus.FINAL, str(review["outcome"])
            else:
                status, final_outcome = ClassificationStatus.PROPOSED, None
            now = self._clock.now()
            approval_id = new_id("apr")
            conn.execute(
                "INSERT INTO approval (id, tenant_id, classification_id, approver_id, approve, reason, at)"
                " VALUES (?,?,?,?,?,?,?)",
                (
                    approval_id,
                    p.tenant_id,
                    classification_id,
                    p.user_id,
                    int(data.approve),
                    reason,
                    to_iso(now),
                ),
            )
            conn.execute(
                "UPDATE classification SET status = ?, final_outcome = ? WHERE tenant_id = ? AND id = ?",
                (status.value, final_outcome, p.tenant_id, classification_id),
            )
            audit.append(
                conn,
                p,
                "classification.approved" if data.approve else "classification.rejected",
                "classification",
                classification_id,
                {
                    "classification_id": classification_id,
                    "approval_id": approval_id,
                    "outcome": str(review["outcome"]),
                    "status": status.value,
                    "reason": reason,
                },
                now,
            )
            return self._load_classification(conn, p.tenant_id, classification_id)

    # ------------------------------------------------------------------ audit and monitoring

    def audit_events(self, p: Principal, limit: int = 100) -> list[AuditEvent]:
        self._require_reader(p)
        with transaction(self._conn, write=False) as conn:
            return audit.events(conn, p.tenant_id, limit)

    def verify_audit(self, p: Principal) -> AuditVerification:
        self._require_reader(p)
        with transaction(self._conn, write=False) as conn:
            return audit.verify(conn, p.tenant_id)

    def stats(self, p: Principal) -> Stats:
        self._require_reader(p)
        day_start = self._day_start()
        with transaction(self._conn, write=False) as conn:
            rows = conn.execute(
                "SELECT agent_outcome, status, cost_usd, cached, latency_ms, created_at FROM classification"
                " WHERE tenant_id = ?",
                (p.tenant_id,),
            ).fetchall()
            reviews = conn.execute(
                "SELECT r.action, c.agent_outcome FROM review r JOIN classification c"
                " ON c.id = r.classification_id AND c.tenant_id = r.tenant_id WHERE r.tenant_id = ?",
                (p.tenant_id,),
            ).fetchall()
        by_outcome: dict[str, int] = {}
        for r in rows:
            by_outcome[r["agent_outcome"]] = by_outcome.get(r["agent_outcome"], 0) + 1
        overrides_by_outcome: dict[str, int] = {}
        for r in reviews:
            if r["action"] == "override":
                overrides_by_outcome[r["agent_outcome"]] = overrides_by_outcome.get(r["agent_outcome"], 0) + 1
        latencies = sorted(int(r["latency_ms"]) for r in rows if not r["cached"])
        total = len(rows)
        return Stats(
            classifications=total,
            by_outcome=by_outcome,
            abstention_rate=_ratio(by_outcome.get(Outcome.NEEDS_LEGAL_REVIEW.value, 0), total),
            reviewed=len(reviews),
            override_rate=_ratio(sum(overrides_by_outcome.values()), len(reviews)),
            overrides_by_outcome=overrides_by_outcome,
            downgrades_pending=sum(
                1 for r in rows if r["status"] == ClassificationStatus.PENDING_APPROVAL.value
            ),
            cost_usd_today=sum(float(r["cost_usd"]) for r in rows if r["created_at"] >= day_start),
            cost_cap_usd_per_day=self._settings.cost_cap_usd_per_day,
            cache_hit_rate=_ratio(sum(1 for r in rows if r["cached"]), total),
            latency_ms_p50=_nearest_rank(latencies, 50),
            latency_ms_p95=_nearest_rank(latencies, 95),
        )

    # ------------------------------------------------------------------ rows <-> models

    @staticmethod
    def _input_hash(data: UseCaseIn) -> str:
        """Ties the audit event to the exact input without copying the use-case text into the trail."""
        return hashlib.sha256(audit.canonical(data.model_dump(mode="json")).encode()).hexdigest()

    @staticmethod
    def _insert_use_case(
        conn: sqlite3.Connection, p: Principal, use_case_id: str, version: int, data: UseCaseIn, now: datetime
    ) -> None:
        conn.execute(
            "INSERT INTO use_case (id, tenant_id, version, input_json, created_by, created_at)"
            " VALUES (?,?,?,?,?,?)",
            (use_case_id, p.tenant_id, version, data.model_dump_json(), p.user_id, to_iso(now)),
        )

    @staticmethod
    def _insert_classification(
        conn: sqlite3.Connection, p: Principal, use_case_id: str, version: int, run: EngineRun, now: datetime
    ) -> str:
        cid = new_id("cls")
        conn.execute(
            "INSERT INTO classification (id, tenant_id, use_case_id, use_case_version, run_json,"
            " agent_outcome, status, final_outcome, cost_usd, cached, latency_ms, created_by, created_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                cid,
                p.tenant_id,
                use_case_id,
                version,
                run.model_dump_json(),
                run.decision.outcome.value,
                ClassificationStatus.PROPOSED.value,
                None,
                run.jev.cost_usd,
                int(run.jev.cached),
                run.jev.latency_ms,
                p.user_id,
                to_iso(now),
            ),
        )
        audit.append(
            conn,
            p,
            "classification.created",
            "classification",
            cid,
            {
                "classification_id": cid,
                "use_case_id": use_case_id,
                "use_case_version": version,
                "agent_outcome": run.decision.outcome.value,
                "policy_version": run.decision.policy_version,
                "corpus_version": run.corpus_version,
                "questions_version": run.questions_version,
                "model": run.jev.model,
                "cost_usd": run.jev.cost_usd,
                "cached": run.jev.cached,
            },
            now,
        )
        return cid

    @staticmethod
    def _use_case(row: sqlite3.Row) -> UseCase:
        return UseCase(
            id=row["id"],
            tenant_id=row["tenant_id"],
            version=row["version"],
            input=UseCaseIn.model_validate_json(row["input_json"]),
            created_by=row["created_by"],
            created_at=from_iso(row["created_at"]),
        )

    @staticmethod
    def _classification_row(conn: sqlite3.Connection, tenant_id: str, classification_id: str) -> sqlite3.Row:
        row: sqlite3.Row | None = conn.execute(
            "SELECT * FROM classification WHERE tenant_id = ? AND id = ?", (tenant_id, classification_id)
        ).fetchone()
        if row is None:
            raise NotFound("classification not found")
        return row

    def _load_classification(
        self, conn: sqlite3.Connection, tenant_id: str, classification_id: str
    ) -> Classification:
        row = self._classification_row(conn, tenant_id, classification_id)
        reviews = [
            Review(
                id=r["id"],
                classification_id=r["classification_id"],
                reviewer_id=r["reviewer_id"],
                action=_review_action(r["action"]),
                outcome=Outcome(r["outcome"]),
                reason=r["reason"],
                at=from_iso(r["at"]),
            )
            for r in conn.execute(
                "SELECT * FROM review WHERE tenant_id = ? AND classification_id = ? ORDER BY at, rowid",
                (tenant_id, classification_id),
            )
        ]
        approvals = [
            Approval(
                id=r["id"],
                classification_id=r["classification_id"],
                approver_id=r["approver_id"],
                approve=bool(r["approve"]),
                reason=r["reason"],
                at=from_iso(r["at"]),
            )
            for r in conn.execute(
                "SELECT * FROM approval WHERE tenant_id = ? AND classification_id = ? ORDER BY at, rowid",
                (tenant_id, classification_id),
            )
        ]
        return Classification(
            id=row["id"],
            tenant_id=row["tenant_id"],
            use_case_id=row["use_case_id"],
            use_case_version=row["use_case_version"],
            run=EngineRun.model_validate_json(row["run_json"]),
            status=ClassificationStatus(row["status"]),
            final_outcome=Outcome(row["final_outcome"]) if row["final_outcome"] is not None else None,
            reviews=reviews,
            approvals=approvals,
            created_by=row["created_by"],
            created_at=from_iso(row["created_at"]),
        )


def _review_action(value: str) -> Literal["confirm", "override"]:
    return "override" if value == "override" else "confirm"
