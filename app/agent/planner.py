"""Understanding the question: rewriting a follow-up to stand alone, then planning the search.

The planner LLM proposes; code decides. Document names it made up are removed, long
"chitchat" is searched anyway, and a question it calls out of scope is still searched,
because it judges scope from document names alone.
"""

from sqlalchemy import select

from app.agent import prompts
from app.agent.run import LLM_FAILURES, Run
from app.agent.schemas import Plan, StandaloneQuestion, SubTask
from app.agent.small_talk import MAX_CHITCHAT_WORDS, small_talk_reply
from app.db.models import Document, DocumentVersion

HISTORY_TURNS = 3  # earlier turns shown when rewriting a follow-up
HISTORY_ANSWER_CHARS = 600


def single_search_plan(question: str) -> Plan:
    """The fallback plan: one text search on the whole question."""
    return Plan(
        question_type="lookup",
        subtasks=[SubTask(id="S1", goal=question, tool="text", query=question)],
    )


def accessible_documents(run: Run) -> list[tuple[str, int, str | None, bool]]:
    """(name, version, date, is current) for every version the user may read."""
    scope = run.scope(history=True)
    rows = run.session.execute(
        select(
            Document.name,
            DocumentVersion.number,
            DocumentVersion.doc_date,
            DocumentVersion.is_current,
        )
        .join(Document)
        .where(DocumentVersion.id.in_(scope.version_ids))
        .order_by(Document.name, DocumentVersion.number)
    ).all()
    return [tuple(r) for r in rows]


class Planner:
    def rewrite_follow_up(self, run: Run) -> None:
        """Make a follow-up ("and in 2024?") a complete question; no call without history."""
        if not run.history:
            return
        with run.trace.step("rewrite follow-up") as step:
            turns = run.history[-HISTORY_TURNS:]
            history = "\n\n".join(
                f"User: {q}\nAssistant: {a[:HISTORY_ANSWER_CHARS]}" for q, a in turns
            )
            prompt = f"<document>\n{history}\n</document>\n\nFollow-up question: {run.question}"
            try:
                rewritten = run.ask(
                    "rewrite follow-up", prompt, StandaloneQuestion, prompts.CONTEXT_SYSTEM
                ).question.strip()
            except LLM_FAILURES as exc:
                rewritten = ""
                step.detail["error"] = str(exc)
            if rewritten:
                run.question = rewritten
            step.detail["standalone"] = run.question

    def plan(self, run: Run) -> Plan:
        if reply := small_talk_reply(run.asked):
            with run.trace.step("plan") as step:
                step.detail["small_talk"] = "matched a greeting, thanks or goodbye; no LLM call"
            return Plan(question_type="chitchat", reply=reply)

        documents = accessible_documents(run)
        with run.trace.step("plan") as step:
            prompt = f"{prompts.documents_block(documents)}\n\nQuestion: {run.question}"
            try:
                plan = run.ask("plan", prompt, Plan, prompts.PLAN_SYSTEM)
            except LLM_FAILURES as exc:
                step.detail["fallback"] = f"single text search ({exc})"
                plan = single_search_plan(run.question)
            self._drop_unknown_documents(plan, {name for name, *_ in documents}, step.detail)
            plan = self._correct(plan, run.question, step.detail)
            step.detail["plan"] = plan.model_dump()
        return plan

    @staticmethod
    def _drop_unknown_documents(plan: Plan, names: set[str], detail: dict) -> None:
        for task in plan.subtasks:
            unknown = [d for d in task.documents if d not in names]
            if unknown:
                detail.setdefault("ignored_documents", []).extend(unknown)
                task.documents = [d for d in task.documents if d in names]

    @staticmethod
    def _correct(plan: Plan, question: str, detail: dict) -> Plan:
        if plan.question_type == "chitchat" and (
            not plan.reply.strip() or len(question.split()) > MAX_CHITCHAT_WORDS
        ):
            plan = Plan(question_type="out_of_scope")  # a real question: search it
            detail["chitchat_overridden"] = True
        if not plan.subtasks and plan.question_type != "chitchat":
            # The planner judges scope from document names alone, and was wrong about facts
            # that sit in multi-year summaries or legal sections. Search anyway; the answer
            # step abstains when the evidence does not answer the question.
            detail["planner_said"] = plan.question_type
            plan = single_search_plan(question)
        return plan
