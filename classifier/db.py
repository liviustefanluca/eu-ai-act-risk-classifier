"""SQLite storage. Every table carries tenant_id and every query filters on it.

One connection is shared by the service, the sandboxes and the token auth. SQLite cannot nest
transactions on one connection, so the lock that serialises them lives on the connection itself
(`Connection.lock`): every component that opens a transaction takes the same lock, without any
module-level state.
"""

from __future__ import annotations

import secrets
import sqlite3
import threading
from collections.abc import Generator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

SCHEMA = """
-- purge_tenant and sandbox must exist before the audit trigger that reads them is created.
CREATE TABLE IF NOT EXISTS purge_tenant (tenant_id TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS sandbox (
    id TEXT PRIMARY KEY,              -- sha256 of the sandbox capability, never the capability itself
    tenant_id TEXT NOT NULL UNIQUE,
    active_user_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS app_user (
    id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    name TEXT NOT NULL,
    roles TEXT NOT NULL,              -- comma-separated Role values
    kind TEXT NOT NULL,               -- human | agent
    token_hash TEXT UNIQUE,           -- sha256 of the bearer token (production mode)
    PRIMARY KEY (tenant_id, id)
);
CREATE TABLE IF NOT EXISTS use_case (
    id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    input_json TEXT NOT NULL,
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (id, version)
);
CREATE INDEX IF NOT EXISTS use_case_by_tenant ON use_case(tenant_id, id);
CREATE TABLE IF NOT EXISTS classification (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    use_case_id TEXT NOT NULL,
    use_case_version INTEGER NOT NULL,
    run_json TEXT NOT NULL,
    agent_outcome TEXT NOT NULL,
    status TEXT NOT NULL,
    final_outcome TEXT,
    cost_usd REAL NOT NULL,
    cached INTEGER NOT NULL,
    latency_ms INTEGER NOT NULL,
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (use_case_id, use_case_version) REFERENCES use_case(id, version)
);
CREATE INDEX IF NOT EXISTS classification_by_tenant ON classification(tenant_id, use_case_id);
CREATE INDEX IF NOT EXISTS classification_by_day ON classification(created_at);
CREATE TABLE IF NOT EXISTS review (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    classification_id TEXT NOT NULL REFERENCES classification(id),
    reviewer_id TEXT NOT NULL,
    action TEXT NOT NULL,
    outcome TEXT NOT NULL,
    reason TEXT NOT NULL,
    at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS review_by_classification ON review(tenant_id, classification_id);
CREATE TABLE IF NOT EXISTS approval (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    classification_id TEXT NOT NULL REFERENCES classification(id),
    approver_id TEXT NOT NULL,
    approve INTEGER NOT NULL,
    reason TEXT NOT NULL,
    at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS approval_by_classification ON approval(tenant_id, classification_id);
CREATE TABLE IF NOT EXISTS audit_event (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id TEXT NOT NULL,
    actor_id TEXT NOT NULL,
    actor_kind TEXT NOT NULL,
    action TEXT NOT NULL,
    entity TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    prev_hash TEXT NOT NULL,
    hash TEXT NOT NULL,
    at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS audit_by_tenant ON audit_event(tenant_id, seq);
-- Append-only: the database refuses edits and deletes of audit events. The only exception is
-- purging a whole demo tenant: it must be flagged in purge_tenant AND still own a sandbox row,
-- so a production tenant's trail can never be deleted through the escape hatch.
CREATE TRIGGER IF NOT EXISTS audit_no_update BEFORE UPDATE ON audit_event
BEGIN SELECT RAISE(ABORT, 'audit_event is append-only'); END;
CREATE TRIGGER IF NOT EXISTS audit_no_delete BEFORE DELETE ON audit_event
WHEN NOT EXISTS (SELECT 1 FROM purge_tenant WHERE tenant_id = OLD.tenant_id)
  OR NOT EXISTS (SELECT 1 FROM sandbox WHERE tenant_id = OLD.tenant_id)
BEGIN SELECT RAISE(ABORT, 'audit_event is append-only'); END;
"""


class Connection(sqlite3.Connection):
    """A connection that carries the lock every transaction on it must hold."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.lock = threading.RLock()


def connect(path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None, factory=Connection)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    if path != ":memory:" and not path.startswith("file::memory:"):
        conn.execute("PRAGMA journal_mode = WAL")
    conn.executescript(SCHEMA)
    return conn


def _lock_of(conn: sqlite3.Connection) -> threading.RLock:
    if isinstance(conn, Connection):
        return conn.lock
    raise TypeError("use db.connect(): transactions need the connection's lock")


@contextmanager
def transaction(conn: sqlite3.Connection, *, write: bool = True) -> Generator[sqlite3.Connection]:
    """BEGIN IMMEDIATE (or DEFERRED for reads) / COMMIT / ROLLBACK, under the connection's lock.

    Reads use a deferred transaction too, so a multi-query read sees one consistent snapshot and
    never observes another thread's half-written transaction on the shared connection.
    """
    with _lock_of(conn):
        conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        try:
            yield conn
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        conn.execute("COMMIT")


def new_id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(8)}"


def to_iso(at: datetime) -> str:
    """Fixed-width UTC ISO string, so stored times sort and compare as text."""
    if at.tzinfo is None:
        raise ValueError("timestamps must be timezone-aware")
    return at.astimezone(UTC).isoformat(timespec="microseconds")


def from_iso(value: str) -> datetime:
    return datetime.fromisoformat(value)
