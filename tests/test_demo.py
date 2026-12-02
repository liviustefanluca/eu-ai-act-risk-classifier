from __future__ import annotations

import sqlite3

import pytest

from classifier import audit
from classifier.auth import TokenAuth
from classifier.demo import DemoSandboxes
from classifier.service import Service
from classifier.types import ActorKind, ApprovalIn, Outcome, ReviewIn, Role, Unauthorized

from .conftest import USE_CASE, FakeClock, FakeEngine, make_settings


def sandboxes(conn: sqlite3.Connection, clock: FakeClock, **overrides: int) -> DemoSandboxes:
    return DemoSandboxes(conn, clock, make_settings(demo=True, **overrides))


def tenant_rows(conn: sqlite3.Connection, tenant_id: str) -> int:
    tables = ("app_user", "use_case", "classification", "review", "approval", "audit_event", "sandbox")
    return sum(
        conn.execute(f"SELECT COUNT(*) FROM {t} WHERE tenant_id = ?", (tenant_id,)).fetchone()[0]
        for t in tables
    )


# ------------------------------------------------------------------ sandboxes


def test_create_seeds_four_fictional_users(conn: sqlite3.Connection, clock: FakeClock) -> None:
    info = sandboxes(conn, clock, sandbox_ttl_hours=24).create()
    assert {(u.id, u.name, tuple(u.roles), u.kind) for u in info.users} == {
        ("ana", "Ana", (Role.ASSESSOR,), ActorKind.HUMAN),
        ("ben", "Ben", (Role.APPROVER,), ActorKind.HUMAN),
        ("cleo", "Cleo", (Role.AUDITOR,), ActorKind.HUMAN),
        ("assistant", "Assistant", (Role.ASSESSOR,), ActorKind.AGENT),
    }
    assert info.active_user_id == "ana"
    assert (info.expires_at - clock.now()).total_seconds() == 24 * 3600
    assert len(info.sandbox_id) >= 20


def test_sandbox_id_is_not_stored_in_plain(conn: sqlite3.Connection, clock: FakeClock) -> None:
    info = sandboxes(conn, clock).create()
    stored = conn.execute("SELECT id FROM sandbox").fetchone()["id"]
    assert stored != info.sandbox_id


def test_principal_defaults_to_the_active_user(conn: sqlite3.Connection, clock: FakeClock) -> None:
    demo = sandboxes(conn, clock)
    info = demo.create()
    p = demo.principal(info.sandbox_id)
    assert (p.user_id, p.tenant_id, p.roles, p.kind) == (
        "ana",
        info.tenant_id,
        frozenset({Role.ASSESSOR}),
        ActorKind.HUMAN,
    )
    assert demo.principal(info.sandbox_id, "assistant").kind is ActorKind.AGENT


def test_switch_user_changes_the_active_user(conn: sqlite3.Connection, clock: FakeClock) -> None:
    demo = sandboxes(conn, clock)
    info = demo.create()
    assert demo.switch_user(info.sandbox_id, "ben").user_id == "ben"
    assert demo.principal(info.sandbox_id).user_id == "ben"


def test_unknown_user_or_sandbox_is_unauthorized(conn: sqlite3.Connection, clock: FakeClock) -> None:
    demo = sandboxes(conn, clock)
    info = demo.create()
    with pytest.raises(Unauthorized):
        demo.principal(info.sandbox_id, "mallory")
    with pytest.raises(Unauthorized):
        demo.switch_user(info.sandbox_id, "mallory")
    with pytest.raises(Unauthorized):
        demo.principal("not-a-sandbox")
    assert demo.principal(info.sandbox_id).user_id == "ana"


def test_expired_sandbox_is_unauthorized(conn: sqlite3.Connection, clock: FakeClock) -> None:
    demo = sandboxes(conn, clock, sandbox_ttl_hours=1)
    info = demo.create()
    clock.advance(hours=1)
    with pytest.raises(Unauthorized):
        demo.principal(info.sandbox_id)


def test_purge_removes_every_row_of_expired_tenants_including_audit(
    conn: sqlite3.Connection, clock: FakeClock
) -> None:
    demo = sandboxes(conn, clock, sandbox_ttl_hours=1)
    settings = make_settings(demo=True, cost_cap_usd_per_day=10)
    service = Service(conn, FakeEngine(outcome=Outcome.HIGH_RISK), clock, settings)
    old = demo.create()
    ana, ben = demo.principal(old.sandbox_id), demo.principal(old.sandbox_id, "ben")
    _, c = service.create_use_case(ana, USE_CASE)
    service.review(ana, c.id, ReviewIn(action="override", outcome=Outcome.NOT_HIGH_RISK, reason="narrow"))
    service.approve(ben, c.id, ApprovalIn(approve=True))
    assert tenant_rows(conn, old.tenant_id) > 10

    clock.advance(minutes=30)
    young = demo.create()
    service.create_use_case(demo.principal(young.sandbox_id), USE_CASE)
    clock.advance(minutes=31)

    assert demo.purge_expired() == 1
    assert tenant_rows(conn, old.tenant_id) == 0
    assert conn.execute("SELECT COUNT(*) FROM purge_tenant").fetchone()[0] == 0
    assert audit.verify(conn, young.tenant_id).ok
    assert audit.verify(conn, young.tenant_id).events_checked == 2
    assert demo.purge_expired() == 0


def test_create_purges_expired_sandboxes_first(conn: sqlite3.Connection, clock: FakeClock) -> None:
    demo = sandboxes(conn, clock, sandbox_ttl_hours=1)
    old = demo.create()
    clock.advance(hours=2)
    demo.create()
    assert tenant_rows(conn, old.tenant_id) == 0


def test_max_sandboxes_evicts_the_oldest(conn: sqlite3.Connection, clock: FakeClock) -> None:
    demo = sandboxes(conn, clock, max_sandboxes=2)
    first = demo.create()
    clock.advance(seconds=1)
    second = demo.create()
    clock.advance(seconds=1)
    third = demo.create()
    with pytest.raises(Unauthorized):
        demo.principal(first.sandbox_id)
    assert tenant_rows(conn, first.tenant_id) == 0
    assert demo.principal(second.sandbox_id).tenant_id == second.tenant_id
    assert demo.principal(third.sandbox_id).tenant_id == third.tenant_id


# ------------------------------------------------------------------ token auth (production)


def test_token_auth_returns_the_principal(conn: sqlite3.Connection) -> None:
    auth = TokenAuth(conn)
    p, token = auth.add_user("acme", "Ana", {Role.ASSESSOR, Role.APPROVER}, ActorKind.HUMAN)
    assert auth.principal_from_bearer(f"Bearer {token}") == p
    assert auth.principal_from_bearer(f"bearer  {token} ") == p
    stored = conn.execute("SELECT token_hash FROM app_user WHERE id = ?", (p.user_id,)).fetchone()[0]
    assert token not in stored


@pytest.mark.parametrize("header", [None, "", "Bearer", "Bearer   ", "Basic abc", "Bearer wrong-token"])
def test_token_auth_rejects_missing_or_invalid(conn: sqlite3.Connection, header: str | None) -> None:
    auth = TokenAuth(conn)
    auth.add_user("acme", "Ana", {Role.ASSESSOR}, ActorKind.HUMAN)
    with pytest.raises(Unauthorized):
        auth.principal_from_bearer(header)


def test_tokens_are_unique_per_user(conn: sqlite3.Connection) -> None:
    auth = TokenAuth(conn)
    a, ta = auth.add_user("acme", "Ana", {Role.ASSESSOR}, ActorKind.HUMAN)
    b, tb = auth.add_user("acme", "Bot", {Role.ASSESSOR}, ActorKind.AGENT)
    assert ta != tb
    assert auth.principal_from_bearer(f"Bearer {tb}") == b
    assert auth.principal_from_bearer(f"Bearer {ta}") == a
