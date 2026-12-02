"""The ASGI app: REST under /modulos/api, MCP under /modulos/mcp, health at /modulos/healthz.

There is no module-level `app`: importing this module must not open a database or read the
environment, so uvicorn builds the app through the factory:

    uvicorn classifier.app:create_app --factory --port 8791

Everything lives under /modulos because the service shares a host (and an nginx vhost) with other
apps; the prefix is part of the routes, not an nginx rewrite, so the URLs FastAPI and MCP generate
are the public ones.
"""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import AsyncGenerator, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Mount, Route
from starlette.types import ASGIApp, Receive, Scope, Send

from . import db
from .api import create_api
from .auth import TokenAuth
from .clock import SystemClock
from .demo import DemoSandboxes
from .engine import ClassifierEngine, build_engine
from .jev import FileCache, HttpJevClient
from .mcp_server import create_mcp, mcp_http_app
from .policy import load_policy
from .ports import Engine
from .questions import CORPUS_VERSION
from .service import Service
from .settings import Settings

logger = logging.getLogger("classifier.app")

PREFIX = "/modulos"
API_PATH = f"{PREFIX}/api"
MCP_PATH = f"{PREFIX}/mcp"
HEALTH_PATH = f"{PREFIX}/healthz"

# Hosts the MCP transport accepts (DNS-rebinding protection). nginx forwards `Host: $host`, so the
# public name arrives without a port; the local entries cover curl on the box and development.
DEFAULT_MCP_ALLOWED_HOSTS: tuple[str, ...] = ("liviustefanluca.cloud", "127.0.0.1:*", "localhost:*")

# Standard LogRecord fields (and uvicorn's ANSI-coloured duplicate) are not repeated as extras.
_LOG_ATTRS = frozenset(logging.LogRecord("", 0, "", 0, "", None, None).__dict__) | {
    "message",
    "asctime",
    "color_message",
}


class _JsonFormatter(logging.Formatter):
    """One JSON object per line, so the Docker json-file log stays greppable and machine-readable."""

    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, object] = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in _LOG_ATTRS and not key.startswith("_"):
                entry[key] = value if isinstance(value, str | int | float | bool | None) else repr(value)
        if record.exc_info:
            entry["exc"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False)


class _DropQueryString(logging.Filter):
    """Access-log lines keep the path but never the query string, which may carry identifiers.

    uvicorn's access record args are (client, method, full_path, http_version, status).
    """

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if isinstance(args, tuple) and len(args) == 5:
            full_path = args[2]
            if isinstance(full_path, str):
                record.args = (*args[:2], full_path.split("?", 1)[0], *args[3:])
        return True


def configure_logging(level: int = logging.INFO) -> None:
    """Route the app's and uvicorn's loggers through one JSON handler on stderr.

    Request bodies and secrets are never logged: nothing here logs a body, `Settings` keeps the key
    as SecretStr, and access lines lose their query string.
    """
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(_JsonFormatter())
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        uv = logging.getLogger(name)
        uv.handlers = []
        uv.propagate = True
        uv.setLevel(level)
    access = logging.getLogger("uvicorn.access")
    if not any(isinstance(f, _DropQueryString) for f in access.filters):
        access.addFilter(_DropQueryString())


class _ExactPathToMount:
    """Serve `path` itself from the Mount at `path` instead of answering with a slash redirect.

    A Starlette Mount only matches `path/...`, so a POST to the bare `/modulos/mcp` would get a 307
    to `/modulos/mcp/`, which many MCP clients do not follow for POST. Rewriting the one exact path
    before routing makes both spellings hit the MCP endpoint directly.
    """

    def __init__(self, app: ASGIApp, *, path: str) -> None:
        self._app = app
        self._path = path
        self._slashed = path + "/"

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["path"] == self._path:
            scope = dict(scope)
            scope["path"] = self._slashed
            scope["raw_path"] = self._slashed.encode()
        await self._app(scope, receive, send)


def create_app(
    settings: Settings | None = None,
    *,
    engine: Engine | None = None,
    mcp_allowed_hosts: Sequence[str] = DEFAULT_MCP_ALLOWED_HOSTS,
    setup_logging: bool = True,
) -> Starlette:
    """Build the whole service. `engine` is injectable so tests never reach Jev over the network."""
    if setup_logging:
        configure_logging()
    settings = settings or Settings()

    policy = load_policy()
    if engine is None:
        jev = HttpJevClient(settings, cache=FileCache(Path(settings.db_path).parent / "jev-cache"))
        engine = build_engine(jev, policy, usd_per_million=settings.jev_input_usd_per_million)
    policy_version = engine.policy.version if isinstance(engine, ClassifierEngine) else policy.version

    conn = db.connect(settings.db_path)
    clock = SystemClock()
    service = Service(conn, engine, clock, settings)
    auth = TokenAuth(conn)
    sandboxes = DemoSandboxes(conn, clock, settings) if settings.demo else None

    api = create_api(service, auth=auth, sandboxes=sandboxes, settings=settings)
    mcp = create_mcp(service, auth=auth, sandboxes=sandboxes, settings=settings)
    mcp_app = mcp_http_app(mcp, allowed_hosts=list(mcp_allowed_hosts))

    health = {"status": "ok", "demo": settings.demo, "policy": policy_version, "corpus": CORPUS_VERSION}

    async def healthz(_: Request) -> JSONResponse:
        return JSONResponse(health, headers={"Cache-Control": "no-store"})

    @asynccontextmanager
    async def lifespan(_: Starlette) -> AsyncGenerator[None]:
        # Starlette never runs a mounted app's lifespan, and the MCP app's lifespan is what starts its
        # session manager, so the parent enters both sub-app lifespans itself.
        async with AsyncExitStack() as stack:
            stack.callback(conn.close)
            await stack.enter_async_context(api.router.lifespan_context(api))
            await stack.enter_async_context(mcp_app.router.lifespan_context(mcp_app))
            logger.info(
                "classifier_started demo=%s policy=%s corpus=%s jev_key_set=%s",
                settings.demo,
                policy_version,
                CORPUS_VERSION,
                bool(settings.ai_gateway_api_key.get_secret_value()),
            )
            yield
            logger.info("classifier_stopping")

    return Starlette(
        routes=[
            Route(HEALTH_PATH, healthz, methods=["GET"]),
            Mount(API_PATH, app=api),
            Mount(MCP_PATH, app=mcp_app),
        ],
        middleware=[Middleware(_ExactPathToMount, path=MCP_PATH)],
        lifespan=lifespan,
    )
