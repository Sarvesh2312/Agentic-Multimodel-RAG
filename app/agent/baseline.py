"""Plain RAG for comparison: one hybrid search on the question, one answer call.

No planning, retries, table SQL or LLM verification. Its claims are code-checked for the
report but none is dropped, so its answers show what an unverified pipeline would say.
"""

from app.agent.evidence import from_hit
from app.agent.graph import (
    LLM_FAILURES,
    AgentResult,
    Run,
    answer_from,
    verify_answer,
)
from app.agent.schemas import Answer
from app.db.database import Database
from app.db.models import User
from app.llm.provider import LLMProvider
from app.retrieval.search import Searcher


class PlainRAG:
    def __init__(self, db: Database, searcher: Searcher, llm: LLMProvider, k: int = 8):
        self.db = db
        self.searcher = searcher
        self.llm = llm
        self.k = k
        self.limits = _Limits()

    def run(self, question: str, user_id: int) -> AgentResult:
        with self.db.session() as session:
            user = session.get(User, user_id)
            if user is None:
                raise ValueError(f"no user with id {user_id}")
            run = Run(self, session, user, question.strip())  # type: ignore[arg-type]
            with run.trace.step("search") as step:
                hits = self.searcher.search(session, run.question, run.scope(), k=self.k)
                items = run.add([from_hit(h, "S1") for h in hits])
                step.detail["evidence"] = [f"{e.id} {e.document} {e.location}" for e in items]
            with run.trace.step("answer") as step:
                if not items:
                    answer = Answer(status="insufficient", missing="no evidence was found")
                else:
                    try:
                        answer = answer_from(run, items)
                    except LLM_FAILURES as exc:
                        answer = Answer(status="insufficient", missing=f"the model failed: {exc}")
                step.detail["status"] = answer.status
            with run.trace.step("check") as step:
                return verify_answer(
                    run,
                    answer,
                    None,
                    use_llm=False,
                    detail=step.detail,
                    mode="baseline",
                    drop_failed=False,
                )


class _Limits:
    """The budget `Run.ask` reads; the baseline makes one call."""

    max_llm_calls = 1
    max_seconds = 240.0
