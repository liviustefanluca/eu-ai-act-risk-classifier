"""Interfaces between modules. Implementations are injected, so tests use fakes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Protocol

from .types import EngineRun, JevResult, Question, UseCaseIn


class Clock(Protocol):
    def now(self) -> datetime:
        """Timezone-aware UTC now."""
        ...


class JevClient(Protocol):
    def evaluate(self, state: Mapping[str, object], questions: Sequence[Question]) -> JevResult:
        """Ask Jev every question about `state` in one call.

        Returns a probability per question id. Raises `UpstreamError` on transport failure or an
        invalid answer, and `BudgetExceeded` when Jev rate-limits us.
        """
        ...


class Engine(Protocol):
    """Questions + Jev + policy. The service only talks to this."""

    def estimate_cost_usd(self, use_case: UseCaseIn) -> float:
        """Upper-bound cost of one classification, used to check the budget before calling Jev."""
        ...

    def run(self, use_case: UseCaseIn) -> EngineRun: ...
