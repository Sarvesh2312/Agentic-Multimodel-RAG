"""Understanding the question: rewriting a follow-up to stand alone, then planning the search.

The planner LLM proposes; code decides. Document names it made up are removed, long
"chitchat" is searched anyway, and a question it calls out of scope is still searched,
because it judges scope from document names alone.
"""

from app.agent import prompts
from app.agent.run import LLM_FAILURES, Run
from app.agent.schemas import Plan, StandaloneQuestion, SubTask
from app.agent.small_talk import MAX_CHITCHAT_WORDS, small_talk_reply
from app.agent.versions import asked_old_versions

HISTORY_TURNS = 3  # earlier turns shown when rewriting a follow-up
HISTORY_ANSWER_CHARS = 600


def single_search_plan(question: str) -> Plan:
    """The fallback plan: one text search on the whole question."""
    return Plan(
        question_type="lookup",
        subtasks=[SubTask(id="S1", goal=question, tool="text", query=question)],
    )


class Planner:
    def find_asked_versions(self, run: Run) -> None:
        """Superseded versions the question names; set before planning, as the searches that
        run during planning use them too."""
        run.asked_versions = asked_old_versions(run.question, run.versions())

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

        versions = run.versions()
        with run.trace.step("plan") as step:
            prompt = f"{prompts.documents_block(versions)}\n\nQuestion: {run.question}"
            try:
                plan = run.ask("plan", prompt, Plan, prompts.PLAN_SYSTEM)
            except LLM_FAILURES as exc:
                step.detail["fallback"] = f"single text search ({exc})"
                plan = single_search_plan(run.question)
            self._drop_unknown_documents(plan, {v.document for v in versions}, step.detail)
            plan = self._correct(plan, run.question, step.detail)
            self._search_asked_versions(plan, run, step.detail)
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
    def _search_asked_versions(plan: Plan, run: Run, detail: dict) -> None:
        """A question about a superseded edition searches old versions in every step, whatever
        the planner said: it often left them out, and then nothing from them was found."""
        if not run.asked_versions:
            return
        detail["asked_versions"] = sorted(
            f"{v.document} {v.describe()}"
            for v in run.versions()
            if v.version_id in run.asked_versions
        )
        forced = [t.id for t in plan.subtasks if not t.history]
        for task in plan.subtasks:
            task.history = True
        if forced:
            detail["history_forced"] = forced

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
