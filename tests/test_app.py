from __future__ import annotations

import importlib.util
import json
import logging
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from pydantic import SecretStr

_MISSING = [m for m in ("classifier.api", "classifier.mcp_server") if importlib.util.find_spec(m) is None]
if _MISSING:
    pytest.skip(f"adapters not written yet: {', '.join(_MISSING)}", allow_module_level=True)

# Imported after the skip check: classifier.app imports both adapters.
from starlette.testclient import TestClient  # noqa: E402

from classifier import app as app_module  # noqa: E402
from classifier.app import DEFAULT_MCP_ALLOWED_HOSTS, create_app  # noqa: E402
from classifier.engine import build_engine  # noqa: E402
from classifier.jev import StaticJev  # noqa: E402
from classifier.policy import load_policy  # noqa: E402
from classifier.questions import CORPUS_VERSION  # noqa: E402

from .conftest import FakeEngine, make_settings  # noqa: E402

SECRET = "sk-test-not-a-real-key"
# A Host the default MCP allow-list accepts ("localhost:*"), so the tests exercise the real defaults.
BASE_URL = "http://localhost:8791"
MCP_HEADERS = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
INITIALIZE = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "test-client", "version": "0"},
    },
}


def _client(tmp_path: Path, *, demo: bool) -> TestClient:
    settings = make_settings(db_path=str(tmp_path / "t.db"), demo=demo, ai_gateway_api_key=SecretStr(SECRET))
    app = create_app(settings, engine=build_engine(StaticJev(0.0)), setup_logging=False)
    return TestClient(app, base_url=BASE_URL)


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    with _client(tmp_path, demo=True) as c:  # `with` runs the lifespan, which starts MCP
        yield c


def test_module_has_no_app_instance_so_import_opens_no_database() -> None:
    assert not hasattr(app_module, "app")


def test_healthz_reports_versions_and_mode_without_secrets(client: TestClient) -> None:
    r = client.get("/modulos/healthz")
    assert r.status_code == 200
    assert r.json() == {
        "status": "ok",
        "demo": True,
        "policy": load_policy().version,
        "corpus": CORPUS_VERSION,
    }
    assert SECRET not in r.text
    assert r.headers["cache-control"] == "no-store"


def test_healthz_reports_production_mode(tmp_path: Path) -> None:
    with _client(tmp_path, demo=False) as c:
        assert c.get("/modulos/healthz").json()["demo"] is False


def test_swagger_ui_and_openapi_are_served_under_the_api_prefix(client: TestClient) -> None:
    docs = client.get("/modulos/api/docs")
    assert docs.status_code == 200
    assert "/modulos/api/openapi.json" in docs.text  # the mount's root_path reaches Swagger UI
    spec = client.get("/modulos/api/openapi.json")
    assert spec.status_code == 200
    assert any(path.startswith("/v1/") for path in spec.json()["paths"])


def test_demo_mode_creates_a_sandbox(client: TestClient) -> None:
    r = client.post("/modulos/api/v1/demo/sandboxes")
    assert r.status_code in (200, 201)
    assert r.json()["sandbox_id"]


def test_mcp_initialize_answers_on_the_bare_path_without_a_redirect(client: TestClient) -> None:
    r = client.post("/modulos/mcp", headers=MCP_HEADERS, json=INITIALIZE, follow_redirects=False)
    assert r.status_code == 200
    assert '"result"' in r.text
    assert "serverInfo" in r.text


def test_mcp_initialize_also_answers_with_a_trailing_slash(client: TestClient) -> None:
    r = client.post("/modulos/mcp/", headers=MCP_HEADERS, json=INITIALIZE, follow_redirects=False)
    assert r.status_code == 200


def test_mcp_rejects_a_host_outside_the_allow_list(client: TestClient) -> None:
    r = client.post(
        "/modulos/mcp",
        headers={**MCP_HEADERS, "Host": "evil.example"},
        json=INITIALIZE,
        follow_redirects=False,
    )
    assert r.status_code != 200


def test_default_mcp_hosts_include_the_public_name() -> None:
    assert "liviustefanluca.cloud" in DEFAULT_MCP_ALLOWED_HOSTS


def test_paths_outside_the_prefix_are_not_served(client: TestClient) -> None:
    assert client.get("/docs").status_code == 404
    assert client.get("/healthz").status_code == 404


def test_json_log_lines_are_single_line_json() -> None:
    record = logging.LogRecord("classifier.x", logging.INFO, __file__, 1, "hello %s", ("world",), None)
    line = app_module._JsonFormatter().format(record)
    assert "\n" not in line
    assert json.loads(line)["msg"] == "hello world"


def test_access_log_drops_the_query_string() -> None:
    record = logging.LogRecord(
        "uvicorn.access",
        logging.INFO,
        __file__,
        1,
        '%s - "%s %s HTTP/%s" %d',
        ("1.2.3.4:5", "GET", "/modulos/api/v1/x?sandbox=secret", "1.1", 200),
        None,
    )
    app_module._DropQueryString().filter(record)
    assert "secret" not in record.getMessage()
    assert "/modulos/api/v1/x" in record.getMessage()


def test_json_log_lines_carry_extras_and_tracebacks() -> None:
    try:
        raise ValueError("boom")
    except ValueError:
        record = logging.LogRecord("x", logging.ERROR, __file__, 1, "failed", None, sys.exc_info())
    record.request_id = "r1"
    record.color_message = "\x1b[31mfailed\x1b[0m"
    entry = json.loads(app_module._JsonFormatter().format(record))
    assert entry["request_id"] == "r1"
    assert "color_message" not in entry
    assert "ValueError: boom" in entry["exc"]


def test_configure_logging_routes_uvicorn_through_one_json_handler() -> None:
    root, access = logging.getLogger(), logging.getLogger("uvicorn.access")
    saved = (root.handlers[:], root.level, access.handlers[:], access.filters[:], access.propagate)
    try:
        app_module.configure_logging()
        app_module.configure_logging()  # idempotent: the access filter is added once
        assert len(root.handlers) == 1
        assert isinstance(root.handlers[0].formatter, app_module._JsonFormatter)
        assert access.handlers == []
        assert access.propagate
        assert sum(isinstance(f, app_module._DropQueryString) for f in access.filters) == 1
    finally:
        root.handlers, access.handlers, access.filters = saved[0], saved[2], saved[3]
        root.setLevel(saved[1])
        access.propagate = saved[4]


def test_without_an_injected_engine_jev_answers_are_cached_next_to_the_database(tmp_path: Path) -> None:
    settings = make_settings(db_path=str(tmp_path / "t.db"), demo=False)
    with TestClient(create_app(settings, setup_logging=False), base_url=BASE_URL) as c:
        assert c.get("/modulos/healthz").json()["policy"] == load_policy().version
    assert (tmp_path / "jev-cache").is_dir()


def test_an_injected_fake_engine_still_reports_the_policy_file_version(tmp_path: Path) -> None:
    settings = make_settings(db_path=str(tmp_path / "t.db"), demo=False)
    with TestClient(create_app(settings, engine=FakeEngine(), setup_logging=False), base_url=BASE_URL) as c:
        assert c.get("/modulos/healthz").json()["policy"] == load_policy().version
