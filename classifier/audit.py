"""Tamper-evident audit trail: one hash chain per tenant.

hash_n = sha256(prev_hash || canonical_json(event_n)). Changing, removing or reordering any event
breaks every hash after it, and verify() names the first broken link. SQLite triggers (db.py) already
refuse UPDATE and DELETE; the chain is what catches someone who drops the triggers first.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Mapping
from datetime import datetime

from pydantic import BaseModel, ConfigDict

from .db import from_iso, to_iso
from .types import ActorKind, Principal

GENESIS = "0" * 64
MAX_EVENTS = 1000


class AuditEvent(BaseModel):
    model_config = ConfigDict(frozen=True)

    seq: int
    actor_id: str
    actor_kind: ActorKind
    action: str
    entity: str
    entity_id: str
    payload: dict[str, object]
    hash: str
    at: datetime


class AuditVerification(BaseModel):
    model_config = ConfigDict(frozen=True)

    ok: bool
    events_checked: int
    first_broken_seq: int | None = None
    head_hash: str | None = None


def canonical(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def _event_hash(prev_hash: str, body: Mapping[str, str]) -> str:
    return hashlib.sha256((prev_hash + canonical(body)).encode()).hexdigest()


def _body(
    tenant_id: str,
    actor_id: str,
    actor_kind: str,
    action: str,
    entity: str,
    entity_id: str,
    payload_json: str,
    at: str,
) -> dict[str, str]:
    return {
        "tenant_id": tenant_id,
        "actor_id": actor_id,
        "actor_kind": actor_kind,
        "action": action,
        "entity": entity,
        "entity_id": entity_id,
        "payload": payload_json,
        "at": at,
    }


def append(
    conn: sqlite3.Connection,
    actor: Principal,
    action: str,
    entity: str,
    entity_id: str,
    payload: Mapping[str, object],
    at: datetime,
) -> str:
    """Append one event and return its hash. Call inside the transaction of the write it records."""
    row = conn.execute(
        "SELECT hash FROM audit_event WHERE tenant_id = ? ORDER BY seq DESC LIMIT 1", (actor.tenant_id,)
    ).fetchone()
    prev_hash: str = row["hash"] if row else GENESIS
    at_iso = to_iso(at)
    payload_json = canonical(dict(payload))
    body = _body(
        actor.tenant_id, actor.user_id, actor.kind.value, action, entity, entity_id, payload_json, at_iso
    )
    h = _event_hash(prev_hash, body)
    conn.execute(
        "INSERT INTO audit_event (tenant_id, actor_id, actor_kind, action, entity, entity_id, payload_json,"
        " prev_hash, hash, at) VALUES (?,?,?,?,?,?,?,?,?,?)",
        (
            actor.tenant_id,
            actor.user_id,
            actor.kind.value,
            action,
            entity,
            entity_id,
            payload_json,
            prev_hash,
            h,
            at_iso,
        ),
    )
    return h


def verify(conn: sqlite3.Connection, tenant_id: str) -> AuditVerification:
    prev_hash = GENESIS
    count = 0
    for r in conn.execute("SELECT * FROM audit_event WHERE tenant_id = ? ORDER BY seq", (tenant_id,)):
        count += 1
        body = _body(
            r["tenant_id"],
            r["actor_id"],
            r["actor_kind"],
            r["action"],
            r["entity"],
            r["entity_id"],
            r["payload_json"],
            r["at"],
        )
        if r["prev_hash"] != prev_hash or _event_hash(prev_hash, body) != r["hash"]:
            return AuditVerification(ok=False, events_checked=count, first_broken_seq=r["seq"])
        prev_hash = r["hash"]
    return AuditVerification(ok=True, events_checked=count, head_hash=prev_hash)


def events(conn: sqlite3.Connection, tenant_id: str, limit: int) -> list[AuditEvent]:
    """The latest `limit` events (capped at MAX_EVENTS), oldest first."""
    limit = max(1, min(limit, MAX_EVENTS))
    rows = conn.execute(
        "SELECT seq, actor_id, actor_kind, action, entity, entity_id, payload_json, hash, at FROM audit_event"
        " WHERE tenant_id = ? ORDER BY seq DESC LIMIT ?",
        (tenant_id, limit),
    ).fetchall()
    return [
        AuditEvent(
            seq=r["seq"],
            actor_id=r["actor_id"],
            actor_kind=ActorKind(r["actor_kind"]),
            action=r["action"],
            entity=r["entity"],
            entity_id=r["entity_id"],
            payload=json.loads(r["payload_json"]),
            hash=r["hash"],
            at=from_iso(r["at"]),
        )
        for r in reversed(rows)
    ]
