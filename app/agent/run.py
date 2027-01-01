"""One question's working state: the user, the evidence found so far, the trace and the
LLM budget. Every LLM call of the agent and the baseline goes through `Run.ask`."""

import time
from dataclasses import dataclass, field
from typing import Protocol

from pydantic import BaseModel, ValidationError
from sqlalchemy.orm import Session

from app.agent.evidence import Evidence
from app.agent.trace import Trace
from app.agent.versions import VersionInfo, readable_versions
from app.db.models import User
from app.llm.provider import LLMError, LLMProvider
from app.retrieval.scope import Scope


class BudgetExceeded(Exception):
    """The question used up its LLM calls or its time."""


# What an LLM step may raise. Each step catches these and degrades instead of failing.
LLM_FAILURES = (LLMError, BudgetExceeded, ValidationError, ValueError)


@dataclass
class Limits:
    max_llm_calls: int = 8
    max_seconds: float = 240
    max_retries: int = 2  # extra retrieval attempts per step
    text_k: int = 6
    question_k: int = 4  # plain search on the whole question, alongside the plan's steps
    wide_k: int = 2  # results from all documents added to a step limited to some
    retry_searches: int = 6  # searches in the corrective round (no LLM calls)
    image_k: int = 2
    table_k: int = 3
    max_evidence: int = 18
    verify_with_llm: bool = True
    sufficient_coverage: float = 0.5
    fallback_calls: int = 2  # extra calls for general knowledge or web, beyond max_llm_calls


class Budget(Protocol):
    """The part of the limits that `Run.ask` enforces."""

    max_llm_calls: int
    max_seconds: float
    fallback_calls: int


@dataclass
class Run:
    """Everything one question needs: user, trace, evidence store and the LLM budget."""

    llm: LLMProvider
    limits: Budget
    session: Session
    user: User
    question: str  # the question as answered: a follow-up is rewritten to stand alone
    asked: str = ""  # the user's own words
    history: list[tuple[str, str]] = field(default_factory=list)  # earlier (question, answer)
    outside: bool = False  # may answer from general knowledge and the web
    trace: Trace = field(default_factory=Trace)
    evidence: list[Evidence] = field(default_factory=list)
    found: dict[str, list[str]] = field(default_factory=dict)  # step id -> evidence ids
    tried: set[str] = field(default_factory=set)  # queries already searched
    calls: int = 0
    in_fallback: bool = False  # answering beyond the documents: extra calls are allowed
    cache_key: str = ""  # answer cache key, set once the question is standalone
    # Superseded versions the question asks about; searched on their own as well.
    asked_versions: frozenset[int] = frozenset()
    _versions: list[VersionInfo] | None = None

    # LLM ---------------------------------------------------------------------------------

    def ask(self, purpose: str, prompt: str, schema: type[BaseModel], system: str):
        """One structured LLM call, within the budget, recorded in the trace."""
        allowed = self.limits.max_llm_calls + (
            self.limits.fallback_calls if self.in_fallback else 0
        )
        if self.calls >= allowed:
            raise BudgetExceeded(f"limit of {allowed} LLM calls reached")
        if time.time() - self.trace.started > self.limits.max_seconds:
            raise BudgetExceeded(f"time limit of {self.limits.max_seconds:.0f}s reached")
        self.calls += 1
        start = time.perf_counter()
        try:
            value, result = self.llm.structured_result(prompt, schema, system=system)
        except LLM_FAILURES as exc:
            self.trace.add_llm(purpose, None, time.perf_counter() - start, error=str(exc))
            raise
        self.trace.add_llm(purpose, result, time.perf_counter() - start)
        return value

    def calls_left(self) -> int:
        return self.limits.max_llm_calls - self.calls

    # Evidence ----------------------------------------------------------------------------

    def add(self, items: list[Evidence]) -> list[Evidence]:
        """Store new evidence with fresh ids; return the stored items (existing ones reused)."""
        known = {e.source_key(): e for e in self.evidence}
        editions = {(v.document, v.number): v for v in self.versions()}
        stored = []
        for item in items:
            step = item.subtask
            if (existing := known.get(item.source_key())) is None:
                item.id = f"E{len(self.evidence) + 1}"
                if info := editions.get((item.document, item.version)):
                    item.edition, item.superseded = info.edition, not info.current
                self.evidence.append(item)
                known[item.source_key()] = existing = item
            ids = self.found.setdefault(step, [])
            if existing.id not in ids:
                ids.append(existing.id)
            stored.append(existing)
        return stored

    # Permissions -------------------------------------------------------------------------

    def scope(self, *, history: bool = False, documents: list[str] | None = None) -> Scope:
        """What this user may read, resolved from the database on every search."""
        return Scope.for_user(self.session, self.user, history=history, documents=documents)

    def versions(self) -> list[VersionInfo]:
        """Every version this user may read, current and superseded, with its edition."""
        if self._versions is None:
            self._versions = readable_versions(self.session, self.scope(history=True))
        return self._versions

    def asked_versions_scope(self) -> Scope | None:
        """Only the superseded versions the question asks about, or None."""
        if not self.asked_versions:
            return None
        return self.scope(history=True).only(self.asked_versions)
