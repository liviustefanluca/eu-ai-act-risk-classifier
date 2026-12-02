"""Shared contracts. Every module imports its models and errors from here.

Changing anything in this file changes the contract between modules: do it in
one place, on purpose, and update the callers in the same change.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# --------------------------------------------------------------------------- outcomes


class Outcome(StrEnum):
    PROHIBITED = "prohibited"  # Art. 5
    HIGH_RISK = "high_risk"  # Art. 6(1) or 6(2)
    NEEDS_LEGAL_REVIEW = "needs_legal_review"  # the agent is not sure; a human must decide
    NOT_HIGH_RISK_ART6_3 = "not_high_risk_art6_3"  # Annex III area, but an Art. 6(3) exception applies
    NOT_HIGH_RISK = "not_high_risk"
    OUT_OF_SCOPE = "out_of_scope"  # Art. 2 exclusion


# Higher = more obligations. "Lighter" means a lower rank.
OUTCOME_RANK: dict[Outcome, int] = {
    Outcome.PROHIBITED: 5,
    Outcome.HIGH_RISK: 4,
    Outcome.NEEDS_LEGAL_REVIEW: 3,
    Outcome.NOT_HIGH_RISK_ART6_3: 2,
    Outcome.NOT_HIGH_RISK: 1,
    Outcome.OUT_OF_SCOPE: 0,
}

# Outcomes a human can make final. NEEDS_LEGAL_REVIEW is never final.
FINAL_OUTCOMES: frozenset[Outcome] = frozenset(OUTCOME_RANK) - {Outcome.NEEDS_LEGAL_REVIEW}

# Final outcomes that remove obligations: they need a second person's approval (four-eyes).
DOWNGRADE_OUTCOMES: frozenset[Outcome] = frozenset(
    {Outcome.NOT_HIGH_RISK_ART6_3, Outcome.NOT_HIGH_RISK, Outcome.OUT_OF_SCOPE}
)

# --------------------------------------------------------------------------- input


class Tri(StrEnum):
    YES = "yes"
    NO = "no"
    UNKNOWN = "unknown"


class DecisionRole(StrEnum):
    DECIDES = "decides"  # the output is the decision about a person
    INFORMS = "informs"  # the output informs a human decision
    NONE = "none"  # no decisions about people


MAX_USE_CASE_CHARS = 6000


class UseCaseIn(BaseModel):
    """What the user tells us about the AI system. Unknown is allowed and raises uncertainty."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    name: str = Field(min_length=2, max_length=120)
    description: str = Field(min_length=10, max_length=3000)
    intended_purpose: str = Field(min_length=5, max_length=1000)
    sector: str = Field(default="", max_length=120)
    affected_persons: str = Field(default="", max_length=300, description="Who the output affects.")
    decision_role: DecisionRole = DecisionRole.NONE
    profiles_natural_persons: Tri = Tri.UNKNOWN
    product_regulation: str = Field(
        default="", max_length=200, description="Annex I law the product falls under, if any (e.g. MDR)."
    )
    third_party_conformity: Tri = Tri.UNKNOWN
    placed_on_eu_market: Tri = Tri.YES
    deployment_context: str = Field(default="", max_length=1000)

    @model_validator(mode="after")
    def _total_length(self) -> UseCaseIn:
        total = sum(len(v) for v in self.model_dump().values() if isinstance(v, str))
        if total > MAX_USE_CASE_CHARS:
            raise ValueError(f"use case text is {total} chars; the limit is {MAX_USE_CASE_CHARS}")
        return self


# --------------------------------------------------------------------------- legal corpus and questions


class QuestionKind(StrEnum):
    SCOPE_EXCLUSION = "scope_exclusion"  # Art. 2: lifts all obligations (exception threshold)
    PROHIBITED = "prohibited"  # Art. 5 (trigger threshold)
    ANNEX_I = "annex_i"  # Art. 6(1) (trigger threshold)
    ANNEX_III = "annex_iii"  # Art. 6(2) + Annex III (trigger threshold)
    PROFILING = "profiling"  # Art. 6(3) last subparagraph: blocks the exceptions (trigger threshold)
    EXCEPTION_6_3 = "exception_6_3"  # Art. 6(3)(a)-(d) (exception threshold)
    TRANSPARENCY = "transparency"  # Art. 50 (trigger threshold)


class CorpusEntry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str  # e.g. "annex3_4_a"
    ref: str  # e.g. "Annex III, point 4(a)"
    title: str  # short label
    summary: str  # our paraphrase, not a quote
    url: str


class Question(BaseModel):
    """One yes/no question Jev answers with a probability."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    kind: QuestionKind
    corpus_id: str
    instructions: str = Field(min_length=20, max_length=1200)


class Citation(BaseModel):
    model_config = ConfigDict(frozen=True)

    corpus_id: str
    ref: str
    title: str
    url: str


# --------------------------------------------------------------------------- Jev


class JevResult(BaseModel):
    """One Jev evaluation: a probability per question ID, plus what it cost."""

    model_config = ConfigDict(frozen=True)

    answers: dict[str, float]  # question id -> probability of "yes", 0..1
    model: str
    input_tokens: int = Field(ge=0)
    cost_usd: float = Field(ge=0)
    latency_ms: int = Field(ge=0)
    cached: bool = False


# --------------------------------------------------------------------------- policy output


class Verdict(StrEnum):
    YES = "yes"
    NO = "no"
    UNCERTAIN = "uncertain"


class Step(BaseModel):
    """One answered question, with the verdict the policy drew from its probability."""

    model_config = ConfigDict(frozen=True)

    question_id: str
    kind: QuestionKind
    citation: Citation
    probability: float = Field(ge=0, le=1)
    verdict: Verdict
    source: Literal["jev", "input"] = "jev"  # "input" when a stated fact decided it (e.g. profiling = yes)


class Obligation(BaseModel):
    model_config = ConfigDict(frozen=True)

    citation: Citation
    text: str


class PolicyConfig(BaseModel):
    """Thresholds. Versioned in policy.yaml and tuned on the eval set."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str
    trigger_yes: float = Field(default=0.6, gt=0, lt=1)  # trigger counts as yes at or above
    trigger_no: float = Field(default=0.15, gt=0, lt=1)  # trigger counts as no at or below
    exception_yes: float = Field(default=0.85, gt=0, lt=1)  # exceptions are claimed only at or above

    @model_validator(mode="after")
    def _ordered(self) -> PolicyConfig:
        if not self.trigger_no < self.trigger_yes:
            raise ValueError("trigger_no must be below trigger_yes")
        return self


class Decision(BaseModel):
    """What the policy concludes from the answers. Pure data; no I/O produced it."""

    model_config = ConfigDict(frozen=True)

    outcome: Outcome
    reasons: list[str]  # plain-language path, e.g. "Annex III 4(a) applies (p=0.93)"
    decisive: list[Citation]  # the provisions that drove the outcome
    obligations: list[Obligation]  # Art. 50 duties, Art. 6(4) documentation, Art. 49(2) registration
    uncertain: list[str]  # question ids that landed between the thresholds
    steps: list[Step]  # every question, for audit and explanation
    policy_version: str


class EngineRun(BaseModel):
    """One full classification run: the decision plus provenance and cost."""

    model_config = ConfigDict(frozen=True)

    decision: Decision
    jev: JevResult
    corpus_version: str
    questions_version: str


# --------------------------------------------------------------------------- people and workflow


class Role(StrEnum):
    ASSESSOR = "assessor"  # creates use cases, reviews classifications
    APPROVER = "approver"  # second pair of eyes on downgrades; can also review
    AUDITOR = "auditor"  # read-only, audit trail


class ActorKind(StrEnum):
    HUMAN = "human"
    AGENT = "agent"  # e.g. Claude over MCP acting on its own: may read and classify, never decide


@dataclass(frozen=True)
class Principal:
    user_id: str
    tenant_id: str
    name: str
    roles: frozenset[Role]
    kind: ActorKind


class ClassificationStatus(StrEnum):
    PROPOSED = "proposed"  # agent output, waiting for a human review
    PENDING_APPROVAL = "pending_approval"  # reviewed to a downgrade, waiting for a second person
    FINAL = "final"
    SUPERSEDED = "superseded"  # the use case changed before this one was final


class UseCase(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    tenant_id: str
    version: int
    input: UseCaseIn
    created_by: str
    created_at: datetime


class ReviewIn(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    action: Literal["confirm", "override"]
    outcome: Outcome | None = Field(default=None, description="Required for override.")
    reason: str = Field(default="", max_length=2000, description="Required for override.")

    @model_validator(mode="after")
    def _override_needs_outcome_and_reason(self) -> ReviewIn:
        if self.action == "override" and (self.outcome is None or not self.reason.strip()):
            raise ValueError("an override needs an outcome and a reason")
        return self


class Review(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    classification_id: str
    reviewer_id: str
    action: Literal["confirm", "override"]
    outcome: Outcome
    reason: str
    at: datetime


class ApprovalIn(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    approve: bool
    reason: str = Field(default="", max_length=2000)


class Approval(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    classification_id: str
    approver_id: str
    approve: bool
    reason: str
    at: datetime


class Classification(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    tenant_id: str
    use_case_id: str
    use_case_version: int
    run: EngineRun
    status: ClassificationStatus
    final_outcome: Outcome | None
    reviews: list[Review]
    approvals: list[Approval]
    created_by: str
    created_at: datetime


class Stats(BaseModel):
    """Monitoring counters for one tenant."""

    classifications: int
    by_outcome: dict[str, int]  # agent outcome -> count
    abstention_rate: float  # share with NEEDS_LEGAL_REVIEW
    reviewed: int  # review decisions (a classification re-reviewed after a rejected approval counts twice)
    override_rate: float  # overrides / review decisions: how often people disagree with the agent
    overrides_by_outcome: dict[str, int]  # agent outcome that got overridden -> count
    downgrades_pending: int
    cost_usd_today: float
    cost_cap_usd_per_day: float
    cache_hit_rate: float
    latency_ms_p50: int
    latency_ms_p95: int


# --------------------------------------------------------------------------- errors


class DomainError(Exception):
    """Base for errors adapters map to a status. `code` is stable and machine-readable."""

    code = "domain_error"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class NotFound(DomainError):  # -> 404
    code = "not_found"


class Forbidden(DomainError):  # -> 403 (role, four-eyes, agent may not decide)
    code = "forbidden"


class Conflict(DomainError):  # -> 409 (wrong state)
    code = "conflict"


class BudgetExceeded(DomainError):  # -> 429
    code = "budget_exceeded"


class UpstreamError(DomainError):  # -> 502 (Jev failed or returned something invalid)
    code = "upstream_error"


class Unauthorized(DomainError):  # -> 401
    code = "unauthorized"
