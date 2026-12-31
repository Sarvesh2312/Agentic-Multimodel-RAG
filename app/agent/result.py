"""What the agent returns: the answer, its checked claims, the evidence and the trace."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from app.agent.evidence import Evidence
from app.agent.schemas import Plan
from app.agent.trace import Trace

if TYPE_CHECKING:
    from app.agent.run import Run


@dataclass
class FinalClaim:
    text: str
    evidence: list[str]
    quote: str
    errors: list[str]
    warnings: list[str]
    verdict: str | None
    kept: bool


@dataclass
class AgentResult:
    question: str
    mode: str
    status: str  # answered | partial | abstained
    answer: str
    claims: list[FinalClaim]
    evidence: list[Evidence]
    plan: Plan | None
    missing: str
    warnings: list[str]
    trace: Trace
    asked: str = ""  # the user's words, before a follow-up was made standalone
    # Where the answer came from: documents | conversation (small talk) | general
    # (the model's own knowledge) | web (search results).
    source: str = "documents"
    # Answer cache: the entry's key, and when the answer was first made if it was reused.
    cache_key: str = ""
    cached_at: float | None = None

    @property
    def cited(self) -> list[Evidence]:
        used = {e for c in self.claims if c.kept for e in c.evidence}
        return [item for item in self.evidence if item.id in used]

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "asked": self.asked or self.question,
            "mode": self.mode,
            "source": self.source,
            "status": self.status,
            "answer": self.answer,
            "missing": self.missing,
            "warnings": self.warnings,
            "claims": [c.__dict__ for c in self.claims],
            "evidence": [e.model_dump() for e in self.evidence],
            "plan": self.plan.model_dump() if self.plan else None,
            "trace": self.trace.to_dict(),
            "cache_key": self.cache_key,
            "cached_at": self.cached_at,
        }

    # Factories ---------------------------------------------------------------------------

    @classmethod
    def plain(cls, run: "Run", text: str, status: str, source: str, plan: Plan | None):
        """An answer without claims: small talk, general knowledge or a refusal."""
        return cls(
            question=run.question,
            asked=run.asked or run.question,
            mode="agent",
            status=status,
            answer=text,
            claims=[],
            evidence=run.evidence,
            plan=plan,
            missing="",
            warnings=[],
            trace=run.trace,
            source=source,
        )

    @classmethod
    def from_cache(cls, data: dict, run: "Run", saved: float) -> "AgentResult":
        """A saved answer, given to this run: its own words and its own trace, which shows the
        hit. The saved trace is not reused, as it may hold another user's follow-up history."""
        return cls(
            question=run.question,
            asked=run.asked or run.question,
            mode=data["mode"],
            status=data["status"],
            answer=data["answer"],
            claims=[FinalClaim(**c) for c in data["claims"]],
            evidence=[Evidence.model_validate(e) for e in data["evidence"]],
            plan=Plan.model_validate(data["plan"]) if data.get("plan") else None,
            missing=data.get("missing", ""),
            warnings=list(data.get("warnings", [])),
            trace=run.trace,
            source=data["source"],
            cache_key=run.cache_key,
            cached_at=saved,
        )
