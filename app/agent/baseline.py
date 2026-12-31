"""Plain RAG for comparison: one hybrid search on the question, one answer call.

No planning, retries, table SQL or LLM verification. Its claims are code-checked for the
report but none is dropped, so its answers show what an unverified pipeline would say.
"""

from dataclasses import dataclass

from app.agent.answering import safe_answer
from app.agent.evidence import from_hit
from app.agent.result import AgentResult
from app.agent.run import Run
from app.agent.verifier import Verifier
from app.db.database import Database
from app.db.models import User
from app.llm.provider import LLMProvider
from app.retrieval.search import Searcher


@dataclass(frozen=True)
class BaselineBudget:
    """The budget `Run.ask` enforces; the baseline makes one call."""

    max_llm_calls: int = 1
    max_seconds: float = 240.0
    fallback_calls: int = 0


class PlainRAG:
    def __init__(self, db: Database, searcher: Searcher, llm: LLMProvider, k: int = 8):
        self.db = db
        self.searcher = searcher
        self.llm = llm
        self.k = k
        self.limits = BaselineBudget()
        self.verifier = Verifier(use_llm=False, drop_failed=False, mode="baseline")

    def run(self, question: str, user_id: int) -> AgentResult:
        with self.db.session() as session:
            user = session.get(User, user_id)
            if user is None:
                raise ValueError(f"no user with id {user_id}")
            run = Run(self.llm, self.limits, session, user, question.strip())
            with run.trace.step("search") as step:
                hits = self.searcher.search(session, run.question, run.scope(), k=self.k)
                items = run.add([from_hit(h, "S1") for h in hits])
                step.detail["evidence"] = [f"{e.id} {e.document} {e.location}" for e in items]
            with run.trace.step("answer") as step:
                answer = safe_answer(run, items)
                step.detail["status"] = answer.status
            with run.trace.step("check") as step:
                return self.verifier.verify(run, answer, None, step.detail)
