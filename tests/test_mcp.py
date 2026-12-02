"""MCP adapter tests through the SDK's own clients.

Demo-mode tests use the in-process `mcp.Client(server)`. Production auth reads the HTTP
`Authorization` header, which the in-process transport does not carry, so those tests drive the real
Streamable HTTP app (mounted the way app.py mounts it) over httpx2's ASGI transport.
"""

from __future__ import annotations

import sqlite3
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from typing import Any

import httpx2
import pytest
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.server.mcpserver import MCPServer
from mcp_types import CallToolResult, TextContent
from starlette.applications import Starlette
from starlette.routing import Mount

from classifier import db
from classifier.auth import TokenAuth
from classifier.demo import DemoSandboxes
from classifier.mcp_server import PrincipalResolver, _bearer, create_mcp, mcp_http_app
from classifier.service import Service
from classifier.settings import Settings
from classifier.types import ActorKind, Outcome, Role, Unauthorized

from .conftest import FakeClock, FakeEngine, make_settings

pytestmark = pytest.mark.anyio

USE_CASE_ARGS: dict[str, Any] = {
    "name": "CV screening",
    "description": "Ranks job applicants by parsing their CVs.",
    "intended_purpose": "Shortlist candidates for interviews.",
    "sector": "employment",
    "affected_persons": "job applicants",
    "decision_role": "informs",
    "profiles_natural_persons": "yes",
}

READ_ONLY_TOOLS = {
    "whoami",
    "list_use_cases",
    "get_use_case",
    "get_classification",
    "list_classifications",
    "lookup_citation",
    "audit_trail",
    "verify_audit_trail",
    "get_stats",
}
ALL_TOOLS = READ_ONLY_TOOLS | {
    "start_demo",
    "switch_user",
    "classify_use_case",
    "reclassify_use_case",
    "review_classification",
    "approve_classification",
}


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def conn() -> Iterator[sqlite3.Connection]:
    c = db.connect(":memory:")
    yield c
    c.close()


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def engine() -> FakeEngine:
    return FakeEngine()


def build(
    conn: sqlite3.Connection, clock: FakeClock, engine: FakeEngine, *, demo: bool
) -> tuple[MCPServer, TokenAuth]:
    settings: Settings = make_settings(demo=demo, cost_cap_usd_per_day=1.0)
    service = Service(conn, engine, clock, settings)
    auth = TokenAuth(conn)
    sandboxes = DemoSandboxes(conn, clock, settings) if demo else None
    return create_mcp(service, auth=auth, sandboxes=sandboxes, settings=settings), auth


@pytest.fixture
def demo_mcp(conn: sqlite3.Connection, clock: FakeClock, engine: FakeEngine) -> MCPServer:
    return build(conn, clock, engine, demo=True)[0]


@pytest.fixture
async def client(demo_mcp: MCPServer) -> AsyncIterator[Client]:
    async with Client(demo_mcp) as c:
        yield c


def error_text(result: CallToolResult) -> str:
    assert result.is_error, result.structured_content
    block = result.content[0]
    assert isinstance(block, TextContent)
    return block.text


def ok(result: CallToolResult) -> dict[str, Any]:
    assert not result.is_error, result.content
    assert isinstance(result.structured_content, dict)
    return result.structured_content


async def call(client: Client, tool: str, **args: Any) -> dict[str, Any]:
    return ok(await client.call_tool(tool, args))


async def start(client: Client) -> str:
    started = await call(client, "start_demo")
    return str(started["sandbox"]["sandbox_id"])


# ------------------------------------------------------------------ listing


async def test_every_tool_is_listed_with_input_and_output_schemas(client: Client) -> None:
    tools = {t.name: t for t in (await client.list_tools()).tools}
    assert set(tools) == ALL_TOOLS
    for name, tool in tools.items():
        assert tool.input_schema["type"] == "object", name
        assert tool.output_schema is not None, name
        assert tool.description, name
    assert tools["classify_use_case"].input_schema["required"] == ["name", "description", "intended_purpose"]
    assert "sandbox_id" in tools["classify_use_case"].input_schema["properties"]
    assert "sandbox_id" not in tools["lookup_citation"].input_schema["properties"]


async def test_read_tools_are_marked_read_only(client: Client) -> None:
    for tool in (await client.list_tools()).tools:
        assert tool.annotations is not None
        assert tool.annotations.read_only_hint is (tool.name in READ_ONLY_TOOLS), tool.name


async def test_descriptions_state_human_decision_rules_and_demo_notice(client: Client) -> None:
    tools = {t.name: t for t in (await client.list_tools()).tools}
    for name in ("classify_use_case", "review_classification", "approve_classification"):
        text = tools[name].description or ""
        assert "never decide" in text
        assert "four-eyes" in text
        assert "needs_legal_review" in text
        assert "demo data only; don't enter confidential information" in text


async def test_production_descriptions_carry_no_demo_notice(
    conn: sqlite3.Connection, clock: FakeClock, engine: FakeEngine
) -> None:
    mcp, _ = build(conn, clock, engine, demo=False)
    tools = {t.name: t for t in await mcp.list_tools()}
    assert "Demo mode:" not in (tools["classify_use_case"].description or "")
    assert "Demo mode" not in (mcp.instructions or "")


async def test_instructions_explain_the_role_and_demo_start(demo_mcp: MCPServer) -> None:
    text = demo_mcp.instructions or ""
    assert "classify_use_case" in text
    assert "not legal advice" in text
    assert "call start_demo first" in text
    for field in ("intended purpose", "profiles natural persons", "third-party conformity"):
        assert field in text


# ------------------------------------------------------------------ demo flow


async def test_demo_downgrade_flow_end_to_end(client: Client, engine: FakeEngine) -> None:
    engine.outcome = Outcome.NOT_HIGH_RISK
    sid = await start(client)

    classified = await call(client, "classify_use_case", sandbox_id=sid, **USE_CASE_ARGS)
    cid = classified["classification"]["id"]
    assert classified["classification"]["status"] == "proposed"
    assert classified["use_case"]["input"]["decision_role"] == "informs"
    assert "second person" in classified["human_decision"]
    assert "not legal advice" in classified["human_decision"]

    reviewed = await call(
        client, "review_classification", sandbox_id=sid, classification_id=cid, action="confirm"
    )
    assert reviewed["status"] == "pending_approval"

    denied = await client.call_tool(
        "approve_classification", {"sandbox_id": sid, "classification_id": cid, "approve": True}
    )
    assert "forbidden: approving needs the approver role" in error_text(denied)

    ben = await call(client, "switch_user", sandbox_id=sid, user="ben")
    assert ben["roles"] == ["approver"]
    approved = await call(
        client, "approve_classification", sandbox_id=sid, classification_id=cid, approve=True
    )
    assert approved["status"] == "final"
    assert approved["final_outcome"] == "not_high_risk"

    await call(client, "switch_user", sandbox_id=sid, user="cleo")
    verification = await call(client, "verify_audit_trail", sandbox_id=sid)
    assert verification["ok"] is True
    trail = await call(client, "audit_trail", sandbox_id=sid, limit=10)
    actions = [e["action"] for e in trail["events"]]
    assert {"use_case.created", "classification.reviewed", "classification.approved"} <= set(actions)
    assert verification["events_checked"] == len(actions)

    stats = await call(client, "get_stats", sandbox_id=sid)
    assert stats["classifications"] == 1
    assert stats["reviewed"] == 1


async def test_agent_identity_cannot_review(client: Client) -> None:
    sid = await start(client)
    await call(client, "switch_user", sandbox_id=sid, user="assistant")
    me = await call(client, "whoami", sandbox_id=sid)
    assert me["kind"] == "agent"
    assert any("never review or approve" in m for m in me["may"])

    classified = await call(client, "classify_use_case", sandbox_id=sid, **USE_CASE_ARGS)
    result = await client.call_tool(
        "review_classification",
        {"sandbox_id": sid, "classification_id": classified["classification"]["id"], "action": "confirm"},
    )
    assert "forbidden: an agent may not review a classification" in error_text(result)


async def test_four_eyes_reviewer_cannot_approve_own_downgrade(client: Client, engine: FakeEngine) -> None:
    engine.outcome = Outcome.OUT_OF_SCOPE
    sid = await start(client)
    classified = await call(client, "classify_use_case", sandbox_id=sid, **USE_CASE_ARGS)
    cid = classified["classification"]["id"]
    await call(client, "switch_user", sandbox_id=sid, user="ben")
    await call(client, "review_classification", sandbox_id=sid, classification_id=cid, action="confirm")

    result = await client.call_tool(
        "approve_classification", {"sandbox_id": sid, "classification_id": cid, "approve": True}
    )
    assert "forbidden: four-eyes" in error_text(result)


async def test_override_without_reason_is_invalid_input(client: Client) -> None:
    sid = await start(client)
    classified = await call(client, "classify_use_case", sandbox_id=sid, **USE_CASE_ARGS)
    result = await client.call_tool(
        "review_classification",
        {
            "sandbox_id": sid,
            "classification_id": classified["classification"]["id"],
            "action": "override",
            "outcome": "not_high_risk",
        },
    )
    assert "invalid_input: Value error, an override needs an outcome and a reason" in error_text(result)


async def test_use_case_validation_names_the_field_not_the_value(client: Client) -> None:
    sid = await start(client)
    result = await client.call_tool(
        "classify_use_case",
        {"sandbox_id": sid, "name": "X", "description": "tiny desc", "intended_purpose": "Shortlist"},
    )
    text = error_text(result)
    assert "invalid_input: name: String should have at least 2 characters" in text
    assert "description: String should have at least 10 characters" in text
    assert "tiny desc" not in text


async def test_reads_and_reclassify(client: Client, engine: FakeEngine) -> None:
    sid = await start(client)
    first = await call(client, "classify_use_case", sandbox_id=sid, **USE_CASE_ARGS)
    uc_id = first["use_case"]["id"]
    assert "confirm or override" in first["human_decision"]

    engine.outcome = Outcome.NEEDS_LEGAL_REVIEW
    second = await call(
        client, "reclassify_use_case", sandbox_id=sid, use_case_id=uc_id, **USE_CASE_ARGS | {"sector": "hr"}
    )
    assert second["use_case"]["version"] == 2
    assert "cannot be confirmed" in second["human_decision"]

    listed = await call(client, "list_use_cases", sandbox_id=sid)
    assert [u["version"] for u in listed["use_cases"]] == [2]
    v1 = await call(client, "get_use_case", sandbox_id=sid, use_case_id=uc_id, version=1)
    assert v1["input"]["sector"] == "employment"
    history = await call(client, "list_classifications", sandbox_id=sid, use_case_id=uc_id)
    assert [c["status"] for c in history["classifications"]] == ["superseded", "proposed"]
    got = await call(
        client, "get_classification", sandbox_id=sid, classification_id=second["classification"]["id"]
    )
    assert got["run"]["decision"]["outcome"] == "needs_legal_review"

    missing = await client.call_tool("get_use_case", {"sandbox_id": sid, "use_case_id": "uc_nope"})
    assert "not_found: use case not found" in error_text(missing)


# ------------------------------------------------------------------ demo principals


async def test_unknown_sandbox_is_unauthorized_without_echoing_the_id(client: Client) -> None:
    guessed = "guessed-sandbox-id-1234567890"
    result = await client.call_tool("whoami", {"sandbox_id": guessed})
    text = error_text(result)
    assert "unauthorized: unknown or expired sandbox" in text
    assert guessed not in text


async def test_demo_tools_need_a_sandbox_id(client: Client) -> None:
    for tool, args in (("whoami", {}), ("switch_user", {"user": "ben"})):
        result = await client.call_tool(tool, args)
        assert "unauthorized: sandbox_id is required in demo mode" in error_text(result)


async def test_demo_needs_sandboxes(conn: sqlite3.Connection, clock: FakeClock, engine: FakeEngine) -> None:
    settings = make_settings(demo=True)
    with pytest.raises(ValueError, match="demo mode needs DemoSandboxes"):
        create_mcp(
            Service(conn, engine, clock, settings), auth=TokenAuth(conn), sandboxes=None, settings=settings
        )


# ------------------------------------------------------------------ production principals


@asynccontextmanager
async def http_client(mcp: MCPServer, headers: dict[str, str]) -> AsyncIterator[Client]:
    """The HTTP app mounted and started exactly as app.py is told to in mcp_http_app's docstring."""
    mcp_app = mcp_http_app(mcp, allowed_hosts=["127.0.0.1:*", "localhost:*"])

    @asynccontextmanager
    async def lifespan(_: Starlette) -> AsyncIterator[None]:
        async with mcp.session_manager.run():
            yield

    parent = Starlette(routes=[Mount("/modulos/mcp", app=mcp_app)], lifespan=lifespan)
    async with parent.router.lifespan_context(parent):
        http = httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=parent), base_url="http://127.0.0.1:8000", headers=headers
        )
        async with (
            http,
            Client(streamable_http_client("http://127.0.0.1:8000/modulos/mcp/", http_client=http)) as c,
        ):
            yield c


async def test_production_without_authorization_is_unauthorized(
    conn: sqlite3.Connection, clock: FakeClock, engine: FakeEngine
) -> None:
    mcp, _ = build(conn, clock, engine, demo=False)
    async with http_client(mcp, {}) as client:
        result = await client.call_tool("whoami", {"sandbox_id": "ignored"})
    assert "unauthorized: missing bearer token" in error_text(result)


async def test_production_bearer_token_identifies_the_caller(
    conn: sqlite3.Connection, clock: FakeClock, engine: FakeEngine
) -> None:
    mcp, auth = build(conn, clock, engine, demo=False)
    ana, token = auth.add_user("t1", "Ana", {Role.ASSESSOR}, ActorKind.HUMAN)
    async with http_client(mcp, {"Authorization": f"Bearer {token}"}) as client:
        me = await call(client, "whoami")
        classified = await call(client, "classify_use_case", **USE_CASE_ARGS)
    assert me["user_id"] == ana.user_id
    assert classified["use_case"]["tenant_id"] == "t1"


async def test_production_rejects_a_wrong_token(
    conn: sqlite3.Connection, clock: FakeClock, engine: FakeEngine
) -> None:
    mcp, _ = build(conn, clock, engine, demo=False)
    async with http_client(mcp, {"Authorization": "Bearer not-a-token"}) as client:
        result = await client.call_tool("whoami", {})
    assert "unauthorized: invalid bearer token" in error_text(result)


async def test_production_call_outside_a_request_is_unauthorized(
    conn: sqlite3.Connection, clock: FakeClock, engine: FakeEngine
) -> None:
    mcp, _ = build(conn, clock, engine, demo=False)
    with pytest.raises(Exception, match="unauthorized: missing bearer token"):
        await mcp.call_tool("whoami", {})


def test_resolver_reads_authorization_in_any_case(conn: sqlite3.Connection) -> None:
    auth = TokenAuth(conn)
    ana, token = auth.add_user("t1", "Ana", {Role.ASSESSOR}, ActorKind.HUMAN)
    resolver = PrincipalResolver(auth, None, demo=False)
    assert resolver.resolve(None, {"AUTHORIZATION": f"Bearer {token}"}) == ana
    assert _bearer(None) is None
    with pytest.raises(Unauthorized):
        resolver.resolve("a-sandbox-id", None)


async def test_start_demo_errors_outside_demo_mode(
    conn: sqlite3.Connection, clock: FakeClock, engine: FakeEngine
) -> None:
    mcp, _ = build(conn, clock, engine, demo=False)
    async with Client(mcp) as client:
        started = await client.call_tool("start_demo", {})
        switched = await client.call_tool("switch_user", {"sandbox_id": "x", "user": "ben"})
        prompts = (await client.list_prompts()).prompts
    assert "forbidden: demo tools are only available in demo mode" in error_text(started)
    assert "forbidden: demo tools are only available in demo mode" in error_text(switched)
    assert prompts == []


# ------------------------------------------------------------------ HTTP transport security


async def test_http_rejects_unknown_host_and_origin(
    conn: sqlite3.Connection, clock: FakeClock, engine: FakeEngine
) -> None:
    mcp, _ = build(conn, clock, engine, demo=False)
    app = mcp_http_app(mcp, allowed_hosts=["liviustefanluca.cloud", "127.0.0.1:*"])
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
    async with app.router.lifespan_context(app):
        transport = httpx2.ASGITransport(app=app)
        async with httpx2.AsyncClient(transport=transport, base_url="https://evil.example") as http:
            assert (await http.post("/", json=body)).status_code == 421
        async with httpx2.AsyncClient(transport=transport, base_url="https://liviustefanluca.cloud") as http:
            bad_origin = await http.post("/", json=body, headers={"Origin": "https://evil.example"})
            assert bad_origin.status_code == 403
            plain_http = await http.post("/", json=body, headers={"Origin": "http://liviustefanluca.cloud"})
            assert plain_http.status_code == 403
            good = await http.post("/", json=body, headers={"Origin": "https://liviustefanluca.cloud"})
            assert good.status_code not in (403, 421)


# ------------------------------------------------------------------ citations and prompt


async def test_lookup_citation_returns_the_corpus_entry(client: Client) -> None:
    entry = await call(client, "lookup_citation", corpus_id="annex3_4_a")
    assert entry["ref"] == "Annex III, point 4(a)"
    assert entry["url"].startswith("https://")
    missing = await client.call_tool("lookup_citation", {"corpus_id": "art_999"})
    assert "not_found: unknown corpus id" in error_text(missing)


async def test_walkthrough_prompt_is_listed_and_renders(client: Client) -> None:
    prompts = {p.name: p for p in (await client.list_prompts()).prompts}
    assert "classify_walkthrough" in prompts
    assert prompts["classify_walkthrough"].arguments in (None, [])
    rendered = await client.get_prompt("classify_walkthrough")
    block = rendered.messages[0].content
    assert isinstance(block, TextContent)
    text = block.text
    order = ["start_demo", "classify_use_case", "review_classification", "approve_classification"]
    order += ["switch_user to ben", "switch_user to assistant", "verify_audit_trail", "get_stats"]
    positions = [text.index(step) for step in order]
    assert positions == sorted(positions)
    assert "CV screening" in text
    assert "not legal advice" in text
