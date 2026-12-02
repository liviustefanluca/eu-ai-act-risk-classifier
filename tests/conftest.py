from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import pytest

from classifier import db
from classifier.service import Service
from classifier.settings import Settings
from classifier.types import (
    ActorKind,
    Decision,
    EngineRun,
    JevResult,
    Outcome,
    Principal,
    Role,
    UseCaseIn,
)

T0 = datetime(2026, 12, 2, 9, 0, tzinfo=UTC)


class FakeClock:
    def __init__(self, now: datetime = T0) -> None:
        self.current = now

    def now(self) -> datetime:
        return self.current

    def advance(self, **kwargs: float) -> None:
        self.current += timedelta(**kwargs)


def make_run(
    outcome: Outcome = Outcome.HIGH_RISK, cost: float = 0.01, cached: bool = False, latency_ms: int = 100
) -> EngineRun:
    return EngineRun(
        decision=Decision(
            outcome=outcome,
            reasons=["fake"],
            decisive=[],
            obligations=[],
            uncertain=[],
            steps=[],
            policy_version="test-policy",
        ),
        jev=JevResult(
            answers={"q": 0.9},
            model="fake-jev",
            input_tokens=10,
            cost_usd=cost,
            latency_ms=latency_ms,
            cached=cached,
        ),
        corpus_version="test-corpus",
        questions_version="test-questions",
    )


@dataclass
class FakeEngine:
    outcome: Outcome = Outcome.HIGH_RISK
    cost: float = 0.01
    estimate: float = 0.01
    cached: bool = False
    latency_ms: int = 100
    error: Exception | None = None
    calls: int = 0

    def estimate_cost_usd(self, use_case: UseCaseIn) -> float:
        return self.estimate

    def run(self, use_case: UseCaseIn) -> EngineRun:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return make_run(self.outcome, self.cost, self.cached, self.latency_ms)


def principal(
    user_id: str, tenant: str = "t1", roles: frozenset[Role] = frozenset({Role.ASSESSOR}), human: bool = True
) -> Principal:
    return Principal(
        user_id=user_id,
        tenant_id=tenant,
        name=user_id.title(),
        roles=roles,
        kind=ActorKind.HUMAN if human else ActorKind.AGENT,
    )


ANA = principal("ana")  # assessor
BEN = principal("ben", roles=frozenset({Role.APPROVER}))
DEV = principal("dev", roles=frozenset({Role.APPROVER}))  # a second approver
CLEO = principal("cleo", roles=frozenset({Role.AUDITOR}))
BOT = principal("bot", roles=frozenset({Role.ASSESSOR, Role.APPROVER}), human=False)
OTHER = principal("olga", tenant="t2", roles=frozenset({Role.ASSESSOR, Role.APPROVER}))

USE_CASE = UseCaseIn(
    name="CV screening",
    description="Ranks job applicants by parsing their CVs.",
    intended_purpose="Shortlist candidates for interviews.",
)


def make_settings(**overrides: object) -> Settings:
    """Settings that ignore the environment and .env, so a developer's DEMO=1 cannot leak into tests."""
    return Settings.model_validate(Settings.model_construct().model_dump() | overrides)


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


@pytest.fixture
def settings() -> Settings:
    return make_settings(demo=False, cost_cap_usd_per_day=1.0)


@pytest.fixture
def service(conn: sqlite3.Connection, engine: FakeEngine, clock: FakeClock, settings: Settings) -> Service:
    return Service(conn, engine, clock, settings)
