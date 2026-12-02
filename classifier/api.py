"""REST adapter. Thin on purpose: every rule lives in service.Service; this only maps HTTP to it.

Request bodies carry use-case text and the sandbox id is a bearer capability, so neither is ever
logged. Domain errors become one JSON shape in one handler; nothing internal reaches the caller.
"""

from __future__ import annotations

import logging
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, Header, Query, Request, status
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict

from .audit import AuditEvent, AuditVerification
from .auth import TokenAuth
from .demo import DemoSandboxes, SandboxInfo
from .questions import get_corpus
from .service import Service
from .settings import Settings
from .types import (
    ApprovalIn,
    BudgetExceeded,
    Classification,
    Conflict,
    CorpusEntry,
    DomainError,
    Forbidden,
    NotFound,
    Principal,
    ReviewIn,
    Stats,
    Unauthorized,
    UpstreamError,
    UseCase,
    UseCaseIn,
)

log = logging.getLogger(__name__)

DemoUserId = Literal["ana", "ben", "cleo", "assistant"]

_STATUS: dict[type[DomainError], int] = {
    NotFound: status.HTTP_404_NOT_FOUND,
    Forbidden: status.HTTP_403_FORBIDDEN,
    Conflict: status.HTTP_409_CONFLICT,
    BudgetExceeded: status.HTTP_429_TOO_MANY_REQUESTS,
    UpstreamError: status.HTTP_502_BAD_GATEWAY,
    Unauthorized: status.HTTP_401_UNAUTHORIZED,
}

_HOW_TO = (
    "Send the header X-Sandbox-Id: <sandbox_id> on every request. Pick who acts with "
    "X-Demo-User: ana (assessor), ben (approver), cleo (auditor) or assistant (an AI agent: it may "
    "create and classify, never review or approve). Without X-Demo-User the sandbox's active user "
    "(ana) acts. Keep the sandbox id private: whoever holds it acts in your sandbox."
)

_DESCRIPTION = """
Assesses whether an AI use case is **prohibited** (Art. 5) or **high-risk** (Art. 6, Annex I and
Annex III) under the EU AI Act (Regulation (EU) 2024/1689), with fixed legal citations.

**Decision support, not legal advice.** The agent proposes; a person decides. A classification
counts only once a human has reviewed it, and outcomes that remove obligations need a second
person's approval (four-eyes).

**Demo mode.** No sign-in: `POST /v1/demo/sandboxes` creates a throwaway sandbox with four
fictional users (ana: assessor, ben: approver, cleo: auditor, assistant: an AI agent). Send
`X-Sandbox-Id` on every request and choose who acts with `X-Demo-User`. Sandboxes expire and
are deleted, and each has a daily classification quota.

**Production.** Send `Authorization: Bearer <token>`.
"""

_REVIEW_RULES = (
    "Only a person can review: an agent principal gets 403. Reviewing needs the assessor or approver "
    "role. `confirm` accepts the agent's outcome; it is refused with 409 when that outcome is "
    "`needs_legal_review`, which a person must replace with `override` (an outcome and a reason). "
    "A review that lands on a lighter outcome than the agent's, or on any outcome that removes "
    "obligations, moves the classification to `pending_approval`; anything else becomes `final`."
)

_APPROVAL_RULES = (
    "Four-eyes on downgrades: a second person with the approver role, not the reviewer, approves or "
    "rejects a classification in `pending_approval` (403 for the reviewer or an agent). Approval makes "
    "it `final`; rejection needs a reason and sends it back to `proposed` for a new review."
)


class ErrorBody(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    error: ErrorBody


class ClassifiedUseCase(BaseModel):
    """A use-case version and the agent's proposed classification of it."""

    model_config = ConfigDict(frozen=True)

    use_case: UseCase
    classification: Classification


class SandboxCreated(SandboxInfo):
    how_to: str


def _errors(*codes: int) -> dict[int | str, dict[str, object]]:
    return {code: {"model": ErrorResponse} for code in codes}


_AUTH_ERRORS = _errors(401, 403)

# Stateless: it only reads the header, and declares the scheme so Swagger shows "Authorize".
_BEARER = HTTPBearer(auto_error=False, description="A token issued with TokenAuth.add_user.")


def create_api(
    service: Service, *, auth: TokenAuth, sandboxes: DemoSandboxes | None, settings: Settings
) -> FastAPI:
    demo = sandboxes is not None
    if demo != settings.demo:
        raise ValueError("pass sandboxes exactly when settings.demo is on")
    app = FastAPI(
        title="EU AI Act high-risk classifier",
        description=_DESCRIPTION,
        version="0.1.0",
        docs_url="/docs",
        openapi_url="/openapi.json",
    )

    @app.exception_handler(DomainError)
    def domain_error(request: Request, exc: DomainError) -> JSONResponse:
        code = next((_STATUS[c] for c in type(exc).__mro__ if c in _STATUS), 500)
        log.info("%s %s -> %d %s", request.method, request.url.path, code, exc.code)
        headers = {"WWW-Authenticate": "Bearer"} if code == 401 and not demo else None
        body = ErrorResponse(error=ErrorBody(code=exc.code, message=exc.message))
        return JSONResponse(body.model_dump(), status_code=code, headers=headers)

    # ------------------------------------------------------------------ principal resolution

    if sandboxes is not None:
        demo_sandboxes = sandboxes

        def demo_principal(
            x_sandbox_id: Annotated[
                str | None,
                Header(
                    alias="X-Sandbox-Id",
                    max_length=128,
                    description="Required. The sandbox_id from POST /v1/demo/sandboxes.",
                ),
            ] = None,
            x_demo_user: Annotated[
                DemoUserId | None,
                Header(
                    alias="X-Demo-User",
                    description="Who acts: ana, ben, cleo or assistant. Default: the sandbox's active user.",
                ),
            ] = None,
        ) -> Principal:
            if not x_sandbox_id:
                raise Unauthorized("send the X-Sandbox-Id header (create one at POST /v1/demo/sandboxes)")
            return demo_sandboxes.principal(x_sandbox_id, x_demo_user)

        caller = Depends(demo_principal)

        @app.post(
            "/v1/demo/sandboxes",
            response_model=SandboxCreated,
            status_code=status.HTTP_201_CREATED,
            tags=["demo"],
            summary="Create a demo sandbox",
            description=(
                "Demo mode only. Creates a throwaway tenant with four fictional users and returns its "
                "sandbox_id. " + _HOW_TO
            ),
        )
        def create_sandbox() -> SandboxCreated:
            info = demo_sandboxes.create()
            return SandboxCreated.model_validate({**info.model_dump(), "how_to": _HOW_TO})

    else:

        def bearer_principal(
            credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_BEARER)],
        ) -> Principal:
            header = None if credentials is None else f"{credentials.scheme} {credentials.credentials}"
            return auth.principal_from_bearer(header)

        caller = Depends(bearer_principal)

    # ------------------------------------------------------------------ use cases

    @app.post(
        "/v1/use-cases",
        response_model=ClassifiedUseCase,
        status_code=status.HTTP_201_CREATED,
        tags=["use cases"],
        summary="Describe a use case and classify it",
        description=(
            "Stores version 1 of the use case and runs the agent on it. The result is a *proposed* "
            "classification: it counts only after a person reviews it. Needs the assessor role "
            "(agents may do this). 429 when the daily cost cap or the sandbox quota is reached; 502 "
            "when the model service fails (nothing is stored)."
        ),
        responses=_errors(401, 403, 429, 502),
    )
    def create_use_case(body: UseCaseIn, p: Principal = caller) -> ClassifiedUseCase:
        use_case, classification = service.create_use_case(p, body)
        return ClassifiedUseCase(use_case=use_case, classification=classification)

    @app.get(
        "/v1/use-cases",
        response_model=list[UseCase],
        tags=["use cases"],
        summary="List use cases",
        description="The latest version of every use case in your tenant.",
        responses=_AUTH_ERRORS,
    )
    def list_use_cases(p: Principal = caller) -> list[UseCase]:
        return service.list_use_cases(p)

    @app.get(
        "/v1/use-cases/{use_case_id}",
        response_model=UseCase,
        tags=["use cases"],
        summary="Get a use case",
        description="The latest version, or the one given by `version`.",
        responses=_errors(401, 403, 404),
    )
    def get_use_case(
        use_case_id: str,
        p: Principal = caller,
        version: Annotated[int | None, Query(ge=1, description="A specific version.")] = None,
    ) -> UseCase:
        return service.get_use_case(p, use_case_id, version)

    @app.post(
        "/v1/use-cases/{use_case_id}/versions",
        response_model=ClassifiedUseCase,
        status_code=status.HTTP_201_CREATED,
        tags=["use cases"],
        summary="Change a use case and classify the new version",
        description=(
            "Stores a new version and classifies it. Classifications of earlier versions that are not "
            "final yet become `superseded`. Needs the assessor role. Same 429/502 rules as creating."
        ),
        responses=_errors(401, 403, 404, 429, 502),
    )
    def new_version(use_case_id: str, body: UseCaseIn, p: Principal = caller) -> ClassifiedUseCase:
        use_case, classification = service.new_version(p, use_case_id, body)
        return ClassifiedUseCase(use_case=use_case, classification=classification)

    @app.get(
        "/v1/use-cases/{use_case_id}/classifications",
        response_model=list[Classification],
        tags=["classifications"],
        summary="List a use case's classifications",
        description="Every classification of every version, with its reviews and approvals.",
        responses=_errors(401, 403, 404),
    )
    def list_classifications(use_case_id: str, p: Principal = caller) -> list[Classification]:
        return service.list_classifications(p, use_case_id)

    # ------------------------------------------------------------------ classifications

    @app.get(
        "/v1/classifications/{classification_id}",
        response_model=Classification,
        tags=["classifications"],
        summary="Get a classification",
        description=(
            "The agent's proposal (outcome, reasons, citations, every answered question) and the human "
            "decisions on it. `final_outcome` is set only once the classification is `final`."
        ),
        responses=_errors(401, 403, 404),
    )
    def get_classification(classification_id: str, p: Principal = caller) -> Classification:
        return service.get_classification(p, classification_id)

    @app.post(
        "/v1/classifications/{classification_id}/reviews",
        response_model=Classification,
        tags=["classifications"],
        summary="Review a proposed classification (a person decides)",
        description=_REVIEW_RULES,
        responses=_errors(401, 403, 404, 409),
    )
    def review(classification_id: str, body: ReviewIn, p: Principal = caller) -> Classification:
        return service.review(p, classification_id, body)

    @app.post(
        "/v1/classifications/{classification_id}/approvals",
        response_model=Classification,
        tags=["classifications"],
        summary="Approve or reject a downgrade (four-eyes)",
        description=_APPROVAL_RULES,
        responses=_errors(401, 403, 404, 409),
    )
    def approve(classification_id: str, body: ApprovalIn, p: Principal = caller) -> Classification:
        return service.approve(p, classification_id, body)

    # ------------------------------------------------------------------ legal corpus

    @app.get(
        "/v1/legal/{corpus_id}",
        response_model=CorpusEntry,
        tags=["legal"],
        summary="Look up a cited provision",
        description=(
            "The provision a citation's `corpus_id` points to: reference, title, our paraphrase (not "
            "a quote) and a link to the official text. No authentication."
        ),
        responses=_errors(404),
    )
    def legal(corpus_id: str) -> CorpusEntry:
        entry = get_corpus().get(corpus_id)
        if entry is None:
            raise NotFound("no provision with that id")
        return entry

    # ------------------------------------------------------------------ audit and monitoring

    @app.get(
        "/v1/audit/events",
        response_model=list[AuditEvent],
        tags=["audit"],
        summary="Read the audit trail",
        description="Your tenant's most recent audit events. Every role may read it.",
        responses=_AUTH_ERRORS,
    )
    def audit_events(
        p: Principal = caller,
        limit: Annotated[int, Query(ge=1, le=1000, description="How many events.")] = 100,
    ) -> list[AuditEvent]:
        return service.audit_events(p, limit)

    @app.get(
        "/v1/audit/verify",
        response_model=AuditVerification,
        tags=["audit"],
        summary="Verify the audit hash chain",
        description=(
            "Recomputes your tenant's hash chain. `ok: false` names the first event that was changed, "
            "removed or reordered."
        ),
        responses=_AUTH_ERRORS,
    )
    def verify_audit(p: Principal = caller) -> AuditVerification:
        return service.verify_audit(p)

    @app.get(
        "/v1/stats",
        response_model=Stats,
        tags=["audit"],
        summary="Monitoring counters",
        description=(
            "Outcome mix, abstention rate (needs_legal_review), override rate (how often people "
            "disagree with the agent), downgrades waiting for approval, cost against the daily cap, "
            "cache hit rate and latency."
        ),
        responses=_AUTH_ERRORS,
    )
    def stats(p: Principal = caller) -> Stats:
        return service.stats(p)

    return app
