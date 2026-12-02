from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from classifier import audit, db
from classifier.audit import GENESIS

from .conftest import ANA, OTHER, T0


def write_events(conn: sqlite3.Connection, n: int = 3) -> list[str]:
    with db.transaction(conn):
        return [
            audit.append(conn, ANA, "test.event", "thing", f"id{i}", {"i": i, "outcome": "high_risk"}, T0)
            for i in range(n)
        ]


def test_chain_links_each_event_to_the_previous(conn: sqlite3.Connection) -> None:
    hashes = write_events(conn)
    rows = conn.execute("SELECT prev_hash, hash FROM audit_event ORDER BY seq").fetchall()
    assert rows[0]["prev_hash"] == GENESIS
    assert [r["hash"] for r in rows] == hashes
    assert rows[1]["prev_hash"] == hashes[0]
    v = audit.verify(conn, ANA.tenant_id)
    assert v.ok
    assert v.events_checked == 3
    assert v.head_hash == hashes[-1]
    assert v.first_broken_seq is None


def test_each_tenant_has_its_own_chain(conn: sqlite3.Connection) -> None:
    write_events(conn)
    with db.transaction(conn):
        audit.append(conn, OTHER, "test.event", "thing", "x", {}, T0)
    row = conn.execute("SELECT prev_hash FROM audit_event WHERE tenant_id = ?", (OTHER.tenant_id,)).fetchone()
    assert row["prev_hash"] == GENESIS
    assert audit.verify(conn, OTHER.tenant_id).events_checked == 1
    assert [e.entity_id for e in audit.events(conn, OTHER.tenant_id, 10)] == ["x"]


def test_empty_chain_verifies(conn: sqlite3.Connection) -> None:
    v = audit.verify(conn, "nobody")
    assert v.ok
    assert v.events_checked == 0
    assert v.head_hash == GENESIS


def test_events_are_oldest_first_and_limited(conn: sqlite3.Connection) -> None:
    write_events(conn, 5)
    events = audit.events(conn, ANA.tenant_id, 2)
    assert [e.entity_id for e in events] == ["id3", "id4"]
    assert events[0].payload == {"i": 3, "outcome": "high_risk"}
    assert events[0].at == T0
    assert events[0].actor_id == "ana"
    assert len(audit.events(conn, ANA.tenant_id, 0)) == 1  # clamped to at least one


def test_update_is_blocked_by_trigger(conn: sqlite3.Connection) -> None:
    write_events(conn)
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute("UPDATE audit_event SET payload_json = '{}' WHERE seq = 2")


def test_delete_is_blocked_by_trigger(conn: sqlite3.Connection) -> None:
    write_events(conn)
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute("DELETE FROM audit_event WHERE seq = 2")


def test_purge_flag_alone_cannot_delete_a_non_sandbox_tenant(conn: sqlite3.Connection) -> None:
    write_events(conn)
    conn.execute("INSERT INTO purge_tenant (tenant_id) VALUES (?)", (ANA.tenant_id,))
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        conn.execute("DELETE FROM audit_event WHERE tenant_id = ?", (ANA.tenant_id,))


def test_tamper_after_dropping_the_trigger_is_detected(tmp_path: Path) -> None:
    path = str(tmp_path / "audit.db")
    conn = db.connect(path)
    write_events(conn)
    conn.close()

    raw = sqlite3.connect(path)  # an attacker with file access, bypassing the app
    raw.execute("DROP TRIGGER audit_no_update")
    raw.execute("""UPDATE audit_event SET payload_json = '{"i":1,"outcome":"not_high_risk"}' WHERE seq = 2""")
    raw.commit()
    raw.close()

    reopened = db.connect(path)
    v = audit.verify(reopened, ANA.tenant_id)
    reopened.close()
    assert not v.ok
    assert v.first_broken_seq == 2
    assert v.events_checked == 2
    assert v.head_hash is None


def test_removed_event_is_detected(tmp_path: Path) -> None:
    path = str(tmp_path / "audit.db")
    conn = db.connect(path)
    write_events(conn)
    conn.close()
    raw = sqlite3.connect(path)
    raw.execute("DROP TRIGGER audit_no_delete")
    raw.execute("DELETE FROM audit_event WHERE seq = 2")
    raw.commit()
    raw.close()
    reopened = db.connect(path)
    assert audit.verify(reopened, ANA.tenant_id).first_broken_seq == 3
    reopened.close()


def test_transaction_rolls_back_on_error(conn: sqlite3.Connection) -> None:
    def append_then_fail() -> None:
        with db.transaction(conn):
            audit.append(conn, ANA, "test.event", "thing", "x", {}, T0)
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        append_then_fail()
    assert audit.verify(conn, ANA.tenant_id).events_checked == 0


def test_transaction_needs_a_connection_from_connect() -> None:
    plain = sqlite3.connect(":memory:")
    with pytest.raises(TypeError), db.transaction(plain):
        pass
    plain.close()


def test_naive_timestamps_are_refused(conn: sqlite3.Connection) -> None:
    with pytest.raises(ValueError, match="timezone-aware"), db.transaction(conn):
        audit.append(conn, ANA, "test.event", "thing", "x", {}, T0.replace(tzinfo=None))


def test_new_id_has_prefix_and_randomness() -> None:
    a, b = db.new_id("uc"), db.new_id("uc")
    assert a.startswith("uc_")
    assert len(a) == len("uc_") + 16
    assert a != b
