"""Demo sandboxes: no sign-in, one throwaway tenant per tester, purged when it expires.

The sandbox id is a bearer capability (whoever holds it acts in that tenant), so only its sha256 is
stored and it must never be logged in full. Demo mode only; production uses auth.TokenAuth.
"""

from __future__ import annotations

import hashlib
import secrets
import sqlite3
from datetime import datetime, timedelta

from pydantic import BaseModel, ConfigDict

from .auth import format_roles, parse_roles
from .db import from_iso, new_id, to_iso, transaction
from .ports import Clock
from .settings import Settings
from .types import ActorKind, Principal, Role, Unauthorized

# (id, name, roles, kind). Fictional people: the demo never holds real personal data.
_SEED: tuple[tuple[str, str, frozenset[Role], ActorKind], ...] = (
    ("ana", "Ana", frozenset({Role.ASSESSOR}), ActorKind.HUMAN),
    ("ben", "Ben", frozenset({Role.APPROVER}), ActorKind.HUMAN),
    ("cleo", "Cleo", frozenset({Role.AUDITOR}), ActorKind.HUMAN),
    ("assistant", "Assistant", frozenset({Role.ASSESSOR}), ActorKind.AGENT),
)
_DEFAULT_USER = "ana"

# Children first: foreign keys point from approval/review to classification to use_case.
_TENANT_TABLES = ("approval", "review", "classification", "use_case", "audit_event", "app_user")


class DemoUser(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    roles: list[Role]
    kind: ActorKind


class SandboxInfo(BaseModel):
    model_config = ConfigDict(frozen=True)

    sandbox_id: str
    tenant_id: str
    users: list[DemoUser]
    active_user_id: str
    expires_at: datetime


def _key(sandbox_id: str) -> str:
    return hashlib.sha256(sandbox_id.encode()).hexdigest()


def _purge_tenant(conn: sqlite3.Connection, tenant_id: str) -> None:
    """Delete every row of one sandbox tenant. Call inside a transaction.

    The audit trigger allows deletes only for a tenant flagged in purge_tenant that still owns a
    sandbox row, so the sandbox row goes last.
    """
    conn.execute("INSERT OR IGNORE INTO purge_tenant (tenant_id) VALUES (?)", (tenant_id,))
    for table in _TENANT_TABLES:
        conn.execute(f"DELETE FROM {table} WHERE tenant_id = ?", (tenant_id,))  # noqa: S608 (fixed names)
    conn.execute("DELETE FROM purge_tenant WHERE tenant_id = ?", (tenant_id,))
    conn.execute("DELETE FROM sandbox WHERE tenant_id = ?", (tenant_id,))


class DemoSandboxes:
    def __init__(self, conn: sqlite3.Connection, clock: Clock, settings: Settings) -> None:
        self._conn = conn
        self._clock = clock
        self._settings = settings

    def create(self) -> SandboxInfo:
        self.purge_expired()
        sandbox_id = secrets.token_urlsafe(16)
        tenant_id = new_id("demo")
        now = self._clock.now()
        expires_at = now + timedelta(hours=self._settings.sandbox_ttl_hours)
        with transaction(self._conn) as conn:
            live: int = conn.execute("SELECT COUNT(*) FROM sandbox").fetchone()[0]
            excess = live - self._settings.max_sandboxes + 1
            if excess > 0:
                oldest = conn.execute(
                    "SELECT tenant_id FROM sandbox ORDER BY created_at, rowid LIMIT ?", (excess,)
                ).fetchall()
                for r in oldest:
                    _purge_tenant(conn, r["tenant_id"])
            conn.execute(
                "INSERT INTO sandbox (id, tenant_id, active_user_id, created_at, expires_at)"
                " VALUES (?,?,?,?,?)",
                (_key(sandbox_id), tenant_id, _DEFAULT_USER, to_iso(now), to_iso(expires_at)),
            )
            conn.executemany(
                "INSERT INTO app_user (id, tenant_id, name, roles, kind, token_hash) VALUES (?,?,?,?,?,NULL)",
                [(uid, tenant_id, name, format_roles(roles), kind.value) for uid, name, roles, kind in _SEED],
            )
        return SandboxInfo(
            sandbox_id=sandbox_id,
            tenant_id=tenant_id,
            users=[
                DemoUser(id=uid, name=name, roles=sorted(roles), kind=kind)
                for uid, name, roles, kind in _SEED
            ],
            active_user_id=_DEFAULT_USER,
            expires_at=from_iso(to_iso(expires_at)),
        )

    def principal(self, sandbox_id: str, user_id: str | None = None) -> Principal:
        with transaction(self._conn, write=False) as conn:
            return self._principal(conn, sandbox_id, user_id)

    def switch_user(self, sandbox_id: str, user_id: str) -> Principal:
        with transaction(self._conn) as conn:
            p = self._principal(conn, sandbox_id, user_id)
            conn.execute("UPDATE sandbox SET active_user_id = ? WHERE id = ?", (p.user_id, _key(sandbox_id)))
            return p

    def purge_expired(self) -> int:
        with transaction(self._conn) as conn:
            expired = conn.execute(
                "SELECT tenant_id FROM sandbox WHERE expires_at <= ?", (to_iso(self._clock.now()),)
            ).fetchall()
            for r in expired:
                _purge_tenant(conn, r["tenant_id"])
        return len(expired)

    def _principal(self, conn: sqlite3.Connection, sandbox_id: str, user_id: str | None) -> Principal:
        sandbox = conn.execute(
            "SELECT tenant_id, active_user_id FROM sandbox WHERE id = ? AND expires_at > ?",
            (_key(sandbox_id), to_iso(self._clock.now())),
        ).fetchone()
        if sandbox is None:
            raise Unauthorized("unknown or expired sandbox")
        uid = user_id if user_id is not None else str(sandbox["active_user_id"])
        user = conn.execute(
            "SELECT id, tenant_id, name, roles, kind FROM app_user WHERE tenant_id = ? AND id = ?",
            (sandbox["tenant_id"], uid),
        ).fetchone()
        if user is None:
            raise Unauthorized("unknown user in this sandbox")
        return Principal(
            user_id=user["id"],
            tenant_id=user["tenant_id"],
            name=user["name"],
            roles=parse_roles(user["roles"]),
            kind=ActorKind(user["kind"]),
        )
