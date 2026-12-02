from __future__ import annotations

import sqlite3

import pytest
from fastapi.testclient import TestClient

from classifier.api import create_api
from classifier.auth import TokenAuth
from classifier.demo import DemoSandboxes
from classifier.service import Service
from classifier.types import ActorKind, Outcome, Role, UpstreamError

from .conftest import FakeClock, FakeEngine, make_settings

USE_CASE_BODY: dict[str, str] = {
    "name": "CV screening",
    "description": "Ranks job applicants by parsing their CVs.",
    "intended_purpose": "Shortlist candidates for interviews.",
}


def demo_client(
    conn: sqlite3.Connection, clock: FakeClock, engine: FakeEngine, **overrides: object
) -> TestClient:
    settings = make_settings(demo=True, **overrides)
    service = Service(conn, engine, clock, settings)
    sandboxes = DemoSandboxes(conn, clock, settings)
    return TestClient(create_api(service, auth=TokenAuth(conn), sandboxes=sandboxes, settings=settings))


def prod_client(conn: sqlite3.Connection, clock: FakeClock, engine: FakeEngine) -> TestClient:
    settings = make_settings(demo=False)
    service = Service(conn, engine, clock, settings)
    return TestClient(create_api(service, auth=TokenAuth(conn), sandboxes=None, settings=settings))


@pytest.fixture
def client(conn: sqlite3.Connection, clock: FakeClock, engine: FakeEngine) -> TestClient:
    return demo_client(conn, clock, engine)


def new_sandbox(client: TestClient) -> str:
    r = client.post("/v1/demo/sandboxes")
    assert r.status_code == 201
    return str(r.json()["sandbox_id"])


def as_user(sandbox_id: str, user: str | None = None) -> dict[str, str]:
    headers = {"X-Sandbox-Id": sandbox_id}
    if user is not None:
        headers["X-Demo-User"] = user
    return headers


def create(client: TestClient, sandbox_id: str, user: str = "ana") -> dict[str, dict[str, object]]:
    r = client.post("/v1/use-cases", json=USE_CASE_BODY, headers=as_user(sandbox_id, user))
    assert r.status_code == 201, r.text
    return r.json()


def classification_id(created: dict[str, dict[str, object]]) -> str:
    return str(created["classification"]["id"])


# ------------------------------------------------------------------ demo flow


def test_demo_flow_downgrade_needs_a_second_person_then_is_final(
    client: TestClient, engine: FakeEngine
) -> None:
    engine.outcome = Outcome.NOT_HIGH_RISK
    sb = new_sandbox(client)
    created = create(client, sb)
    cid = classification_id(created)
    assert created["classification"]["status"] == "proposed"

    r = client.post(f"/v1/classifications/{cid}/reviews", json={"action": "confirm"}, headers=as_user(sb))
    assert r.status_code == 200
    assert r.json()["status"] == "pending_approval"
    assert r.json()["final_outcome"] is None

    r = client.post(f"/v1/classifications/{cid}/approvals", json={"approve": True}, headers=as_user(sb))
    assert r.status_code == 403
    assert r.json()["error"]["code"] == "forbidden"

    r = client.post(
        f"/v1/classifications/{cid}/approvals", json={"approve": True}, headers=as_user(sb, "ben")
    )
    assert r.status_code == 200
    assert r.json()["status"] == "final"
    assert r.json()["final_outcome"] == "not_high_risk"

    r = client.get("/v1/audit/verify", headers=as_user(sb, "cleo"))
    assert r.status_code == 200
    assert r.json()["ok"] is True
    assert r.json()["events_checked"] >= 3


def test_sandbox_response_explains_the_headers(client: TestClient) -> None:
    body = client.post("/v1/demo/sandboxes").json()
    assert "X-Sandbox-Id" in body["how_to"]
    assert "X-Demo-User" in body["how_to"]
    assert body["active_user_id"] == "ana"
    assert {u["id"] for u in body["users"]} == {"ana", "ben", "cleo", "assistant"}


def test_without_demo_user_the_active_user_acts(client: TestClient) -> None:
    sb = new_sandbox(client)
    r = client.post("/v1/use-cases", json=USE_CASE_BODY, headers=as_user(sb))
    assert r.status_code == 201
    assert r.json()["use_case"]["created_by"] == "ana"


def test_four_eyes_reviewer_cannot_approve_own_downgrade(client: TestClient) -> None:
    sb = new_sandbox(client)
    cid = classification_id(create(client, sb))  # agent says high_risk
    r = client.post(
        f"/v1/classifications/{cid}/reviews",
        json={"action": "override", "outcome": "not_high_risk", "reason": "Only ranks, a person decides."},
        headers=as_user(sb, "ben"),
    )
    assert r.json()["status"] == "pending_approval"
    r = client.post(
        f"/v1/classifications/{cid}/approvals", json={"approve": True}, headers=as_user(sb, "ben")
    )
    assert r.status_code == 403
    assert "four-eyes" in r.json()["error"]["message"]


def test_rejected_downgrade_goes_back_to_proposed(client: TestClient, engine: FakeEngine) -> None:
    engine.outcome = Outcome.OUT_OF_SCOPE
    sb = new_sandbox(client)
    cid = classification_id(create(client, sb))
    client.post(f"/v1/classifications/{cid}/reviews", json={"action": "confirm"}, headers=as_user(sb))
    r = client.post(
        f"/v1/classifications/{cid}/approvals",
        json={"approve": False, "reason": "Art. 2 does not apply."},
        headers=as_user(sb, "ben"),
    )
    assert r.status_code == 200
    assert r.json()["status"] == "proposed"


def test_agent_may_classify_but_not_review(client: TestClient) -> None:
    sb = new_sandbox(client)
    created = create(client, sb, user="assistant")
    cid = classification_id(created)
    r = client.post(
        f"/v1/classifications/{cid}/reviews", json={"action": "confirm"}, headers=as_user(sb, "assistant")
    )
    assert r.status_code == 403
    assert r.json() == {
        "error": {
            "code": "forbidden",
            "message": "an agent may not review a classification; a person must decide",
        }
    }


def test_needs_legal_review_cannot_be_confirmed(client: TestClient, engine: FakeEngine) -> None:
    engine.outcome = Outcome.NEEDS_LEGAL_REVIEW
    sb = new_sandbox(client)
    cid = classification_id(create(client, sb))
    r = client.post(f"/v1/classifications/{cid}/reviews", json={"action": "confirm"}, headers=as_user(sb))
    assert r.status_code == 409
    assert r.json()["error"]["code"] == "conflict"


def test_auditor_cannot_create_use_case(client: TestClient) -> None:
    sb = new_sandbox(client)
    r = client.post("/v1/use-cases", json=USE_CASE_BODY, headers=as_user(sb, "cleo"))
    assert r.status_code == 403


# ------------------------------------------------------------------ errors


def test_sandbox_quota_exceeded_is_429_with_error_body(
    conn: sqlite3.Connection, clock: FakeClock, engine: FakeEngine
) -> None:
    client = demo_client(conn, clock, engine, sandbox_classifications_per_day=1)
    sb = new_sandbox(client)
    create(client, sb)
    r = client.post("/v1/use-cases", json=USE_CASE_BODY, headers=as_user(sb))
    assert r.status_code == 429
    assert r.json() == {
        "error": {"code": "budget_exceeded", "message": "this sandbox has used its classifications for today"}
    }


def test_engine_upstream_error_is_502_and_hides_details(client: TestClient, engine: FakeEngine) -> None:
    engine.error = UpstreamError("model service failed")
    sb = new_sandbox(client)
    r = client.post("/v1/use-cases", json=USE_CASE_BODY, headers=as_user(sb))
    assert r.status_code == 502
    assert r.json() == {"error": {"code": "upstream_error", "message": "model service failed"}}
    assert client.get("/v1/use-cases", headers=as_user(sb)).json() == []


def test_unknown_classification_is_404(client: TestClient) -> None:
    sb = new_sandbox(client)
    r = client.get("/v1/classifications/cls_missing", headers=as_user(sb))
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "not_found"


def test_other_sandbox_cannot_read_use_case(client: TestClient) -> None:
    first, second = new_sandbox(client), new_sandbox(client)
    use_case_id = create(client, first)["use_case"]["id"]
    assert client.get(f"/v1/use-cases/{use_case_id}", headers=as_user(first)).status_code == 200
    r = client.get(f"/v1/use-cases/{use_case_id}", headers=as_user(second))
    assert r.status_code == 404
    assert client.get("/v1/use-cases", headers=as_user(second)).json() == []


def test_missing_sandbox_header_is_401(client: TestClient) -> None:
    r = client.get("/v1/use-cases")
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "unauthorized"
    assert "www-authenticate" not in r.headers


def test_unknown_sandbox_is_401(client: TestClient) -> None:
    r = client.get("/v1/use-cases", headers=as_user("not-a-sandbox"))
    assert r.status_code == 401
    assert r.json()["error"]["message"] == "unknown or expired sandbox"


def test_expired_sandbox_is_401(client: TestClient, clock: FakeClock) -> None:
    sb = new_sandbox(client)
    clock.advance(hours=25)
    assert client.get("/v1/use-cases", headers=as_user(sb)).status_code == 401


def test_unknown_demo_user_is_422(client: TestClient) -> None:
    sb = new_sandbox(client)
    assert client.get("/v1/use-cases", headers=as_user(sb, "mallory")).status_code == 422


def test_invalid_use_case_is_422(client: TestClient) -> None:
    sb = new_sandbox(client)
    r = client.post("/v1/use-cases", json={**USE_CASE_BODY, "name": "x"}, headers=as_user(sb))
    assert r.status_code == 422


def test_override_without_reason_is_422(client: TestClient) -> None:
    sb = new_sandbox(client)
    cid = classification_id(create(client, sb))
    r = client.post(
        f"/v1/classifications/{cid}/reviews",
        json={"action": "override", "outcome": "not_high_risk"},
        headers=as_user(sb),
    )
    assert r.status_code == 422


def test_audit_limit_out_of_range_is_422(client: TestClient) -> None:
    sb = new_sandbox(client)
    assert client.get("/v1/audit/events?limit=0", headers=as_user(sb)).status_code == 422
    assert client.get("/v1/audit/events?limit=1001", headers=as_user(sb)).status_code == 422


# ------------------------------------------------------------------ remaining routes


def test_new_version_supersedes_and_both_versions_stay_readable(client: TestClient) -> None:
    sb = new_sandbox(client)
    use_case_id = create(client, sb)["use_case"]["id"]
    changed = {**USE_CASE_BODY, "description": "Ranks job applicants and rejects the bottom half."}
    r = client.post(f"/v1/use-cases/{use_case_id}/versions", json=changed, headers=as_user(sb))
    assert r.status_code == 201
    assert r.json()["use_case"]["version"] == 2

    latest = client.get(f"/v1/use-cases/{use_case_id}", headers=as_user(sb)).json()
    first = client.get(f"/v1/use-cases/{use_case_id}?version=1", headers=as_user(sb)).json()
    assert (latest["version"], first["version"]) == (2, 1)

    r = client.get(f"/v1/use-cases/{use_case_id}/classifications", headers=as_user(sb))
    assert sorted(c["status"] for c in r.json()) == ["proposed", "superseded"]


def test_get_classification_returns_agent_proposal(client: TestClient) -> None:
    sb = new_sandbox(client)
    cid = classification_id(create(client, sb))
    r = client.get(f"/v1/classifications/{cid}", headers=as_user(sb, "cleo"))
    assert r.status_code == 200
    assert r.json()["run"]["decision"]["outcome"] == "high_risk"


def test_audit_events_and_stats(client: TestClient) -> None:
    sb = new_sandbox(client)
    create(client, sb)
    events = client.get("/v1/audit/events?limit=5", headers=as_user(sb, "cleo")).json()
    assert len(events) >= 1
    assert all(e["actor_id"] == "ana" for e in events)
    stats = client.get("/v1/stats", headers=as_user(sb, "cleo")).json()
    assert stats["classifications"] == 1
    assert stats["by_outcome"] == {"high_risk": 1}


# ------------------------------------------------------------------ legal corpus


def test_legal_lookup_needs_no_auth(client: TestClient) -> None:
    r = client.get("/v1/legal/art2")
    assert r.status_code == 200
    assert r.json()["id"] == "art2"
    assert r.json()["url"].startswith("http")


def test_legal_lookup_unknown_id_is_404(client: TestClient) -> None:
    r = client.get("/v1/legal/art999")
    assert r.status_code == 404
    assert r.json() == {"error": {"code": "not_found", "message": "no provision with that id"}}


# ------------------------------------------------------------------ production mode


def test_production_without_token_is_401_with_challenge(
    conn: sqlite3.Connection, clock: FakeClock, engine: FakeEngine
) -> None:
    client = prod_client(conn, clock, engine)
    r = client.get("/v1/use-cases")
    assert r.status_code == 401
    assert r.headers["www-authenticate"] == "Bearer"
    assert r.json()["error"]["code"] == "unauthorized"


def test_production_invalid_token_is_401(
    conn: sqlite3.Connection, clock: FakeClock, engine: FakeEngine
) -> None:
    client = prod_client(conn, clock, engine)
    r = client.get("/v1/use-cases", headers={"Authorization": "Bearer nope"})
    assert r.status_code == 401
    assert r.headers["www-authenticate"] == "Bearer"


def test_production_valid_token_works(conn: sqlite3.Connection, clock: FakeClock, engine: FakeEngine) -> None:
    client = prod_client(conn, clock, engine)
    _, token = TokenAuth(conn).add_user("acme", "Ana", {Role.ASSESSOR}, ActorKind.HUMAN)
    headers = {"Authorization": f"Bearer {token}"}
    r = client.post("/v1/use-cases", json=USE_CASE_BODY, headers=headers)
    assert r.status_code == 201
    assert r.json()["use_case"]["tenant_id"] == "acme"
    assert len(client.get("/v1/use-cases", headers=headers).json()) == 1


def test_production_has_no_sandbox_route(
    conn: sqlite3.Connection, clock: FakeClock, engine: FakeEngine
) -> None:
    client = prod_client(conn, clock, engine)
    assert client.post("/v1/demo/sandboxes").status_code == 404


def test_production_ignores_sandbox_headers(
    conn: sqlite3.Connection, clock: FakeClock, engine: FakeEngine
) -> None:
    client = prod_client(conn, clock, engine)
    assert client.get("/v1/use-cases", headers=as_user("anything", "ana")).status_code == 401


def test_sandboxes_must_match_demo_setting(
    conn: sqlite3.Connection, clock: FakeClock, engine: FakeEngine
) -> None:
    settings = make_settings(demo=False)
    service = Service(conn, engine, clock, settings)
    with pytest.raises(ValueError, match=r"settings\.demo"):
        create_api(
            service, auth=TokenAuth(conn), sandboxes=DemoSandboxes(conn, clock, settings), settings=settings
        )


# ------------------------------------------------------------------ OpenAPI


def test_openapi_lists_routes_and_demo_headers(client: TestClient) -> None:
    spec = client.get("/openapi.json").json()
    assert spec["info"]["title"] == "EU AI Act high-risk classifier"
    assert "not legal advice" in spec["info"]["description"]
    assert set(spec["paths"]) == {
        "/v1/demo/sandboxes",
        "/v1/use-cases",
        "/v1/use-cases/{use_case_id}",
        "/v1/use-cases/{use_case_id}/versions",
        "/v1/use-cases/{use_case_id}/classifications",
        "/v1/classifications/{classification_id}",
        "/v1/classifications/{classification_id}/reviews",
        "/v1/classifications/{classification_id}/approvals",
        "/v1/legal/{corpus_id}",
        "/v1/audit/events",
        "/v1/audit/verify",
        "/v1/stats",
    }
    params = spec["paths"]["/v1/use-cases"]["get"]["parameters"]
    headers = {p["name"]: p for p in params if p["in"] == "header"}
    assert set(headers) == {"X-Sandbox-Id", "X-Demo-User"}
    assert all(p["description"] for p in headers.values())
    assert "parameters" not in spec["paths"]["/v1/legal/{corpus_id}"]["get"] or all(
        p["in"] == "path" for p in spec["paths"]["/v1/legal/{corpus_id}"]["get"]["parameters"]
    )


def test_production_openapi_declares_bearer_auth(
    conn: sqlite3.Connection, clock: FakeClock, engine: FakeEngine
) -> None:
    spec = prod_client(conn, clock, engine).get("/openapi.json").json()
    assert spec["components"]["securitySchemes"]["HTTPBearer"]["scheme"] == "bearer"
    assert "/v1/demo/sandboxes" not in spec["paths"]


def test_swagger_ui_is_served(client: TestClient) -> None:
    assert client.get("/docs").status_code == 200
