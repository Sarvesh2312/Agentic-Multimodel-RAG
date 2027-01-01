"""Gathering evidence: each plan step with its tool, a safety-net search on the whole
question, and at most one corrective round when the answer reports a gap.

Everything here is search and code; the only LLM call fills a multi-hop placeholder
("{S1}") with what an earlier step found.
"""

from concurrent.futures import Future, ThreadPoolExecutor

from app.agent import prompts
from app.agent.evidence import from_hit
from app.agent.run import LLM_FAILURES, Limits, Run
from app.agent.schemas import PLACEHOLDER, Answer, FilledQuery, Plan, SubTask
from app.agent.tools import ResearchTool
from app.db.database import Database
from app.retrieval.search import Hit, Searcher

MULTI_HOP_EVIDENCE = 6  # items of an earlier step shown when filling a placeholder
WHOLE_QUESTION = "Q"  # evidence ids found by the safety-net search
CORRECTIVE = "R"  # evidence ids found by the corrective round
_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="search")


def evidence_labels(items) -> list[str]:
    return [f"{e.id} {e.document} {e.location}" for e in items]


class Researcher:
    def __init__(
        self,
        searcher: Searcher,
        limits: Limits,
        tools: dict[str, ResearchTool],
        db: Database | None = None,  # lets a search run in parallel, in its own session
    ):
        self.searcher = searcher
        self.limits = limits
        self.tools = tools
        self.db = db

    def start_whole_question_search(self, run: Run) -> "Future[list[Hit]] | None":
        """Start the safety-net search now, so it runs while the planner LLM is working."""
        if self.db is None:
            return None
        question, k = run.question, self.limits.question_k
        scope = run.scope(history=bool(run.asked_versions))

        def search() -> list[Hit]:
            with self.db.session() as session:
                return self.searcher.search(session, question, scope, k=k)

        return _POOL.submit(search)

    def search_whole_question(self, run: Run, started: "Future[list[Hit]] | None" = None) -> None:
        """A plain hybrid search on the question, alongside the plan's own steps."""
        with run.trace.step("search question") as step:
            if started is not None:
                hits = started.result()
                step.detail["ran_during_planning"] = True
            else:
                scope = run.scope(history=bool(run.asked_versions))
                hits = self.searcher.search(
                    run.session, run.question, scope, k=self.limits.question_k
                )
            run.tried.add(run.question)
            stored = run.add([from_hit(h, WHOLE_QUESTION) for h in hits])
            step.detail["evidence"] = evidence_labels(stored)
            if pinned := run.asked_versions_scope():
                hits = self.searcher.search(
                    run.session, run.question, pinned, k=self.limits.question_k
                )
                stored = run.add([from_hit(h, WHOLE_QUESTION) for h in hits])
                step.detail["asked_versions_evidence"] = evidence_labels(stored)

    def research(self, run: Run, task: SubTask) -> None:
        """Run one step: its query, then its rewordings, then without its document filter,
        until the tool reports enough evidence."""
        tool = self.tools[task.tool]
        with run.trace.step(f"research {task.id} ({task.tool})") as step:
            query = self._fill_placeholders(run, task, step.detail)
            attempts = [(query, task.documents)]
            attempts += [(alt, task.documents) for alt in task.alt_queries]
            if task.documents:
                attempts.append((query, []))  # corrective: widen to every document
            attempts = attempts[: 1 + self.limits.max_retries]
            tried = []
            for number, (q, documents) in enumerate(attempts, 1):
                scope = run.scope(history=task.history, documents=documents or None)
                if documents and not scope.version_ids:
                    scope = run.scope(history=task.history)
                found = tool.retrieve(run, task, q, scope)
                stored = run.add(found.items)
                tried.append(
                    {
                        "attempt": number,
                        "query": q,
                        "documents": documents,
                        "sufficient": found.sufficient,
                        "evidence": evidence_labels(stored),
                        **found.info,
                    }
                )
                run.tried.add(q)
                if found.sufficient:
                    break
            if pinned := run.asked_versions_scope():
                # Searched on their own too: in a search over every version, the current
                # one often outranks the superseded edition the question is about.
                own = self.tools["image" if task.tool == "image" else "text"]
                found = own.retrieve(run, task, query, pinned)
                step.detail["asked_versions_evidence"] = evidence_labels(run.add(found.items))
            if task.documents and task.tool != "image":
                # A document filter is a hint: keep the best results from every document too.
                hits = self.searcher.search(
                    run.session, query, run.scope(history=task.history), k=self.limits.wide_k
                )
                stored = run.add([from_hit(h, task.id) for h in hits])
                step.detail["widened"] = evidence_labels(stored)
            step.detail["attempts"] = tried

    def corrective_round(self, run: Run, plan: Plan, answer: Answer) -> None:
        """Search again with the gap the answer reported and the plan's unused rephrasings,
        over every document; no LLM call. The answer step then runs once more."""
        with run.trace.step("corrective retrieval") as step:
            queries = self._corrective_queries(run, plan, answer)
            history = any(t.history for t in plan.subtasks)
            searched = []
            for q in queries:
                hits = self.searcher.search(
                    run.session, q, run.scope(history=history), k=self.limits.question_k
                )
                run.tried.add(q)
                stored = run.add([from_hit(h, CORRECTIVE) for h in hits])
                searched.append({"query": q, "evidence": [e.id for e in stored]})
            step.detail["reason"] = f"answer was {answer.status}: {answer.missing}"
            step.detail["searches"] = searched

    def _corrective_queries(self, run: Run, plan: Plan, answer: Answer) -> list[str]:
        # The reported gap first, then each step's rephrasings in turn, so every side of a
        # comparison gets searched before any side is searched twice.
        per_step = [[*t.alt_queries, t.goal] for t in plan.subtasks]
        queries = [answer.missing] if answer.missing else []
        for rank in range(max(len(q) for q in per_step)):
            queries += [q[rank] for q in per_step if rank < len(q)]
        queries = [q for q in dict.fromkeys(queries) if q not in run.tried]
        return queries[: self.limits.retry_searches]

    @staticmethod
    def _fill_placeholders(run: Run, task: SubTask, detail: dict) -> str:
        """Put what earlier steps found into a multi-hop query ("{S1} compensation")."""
        needed = PLACEHOLDER.findall(task.query)
        if not needed:
            return task.query
        by_id = {e.id: e for e in run.evidence}
        found = [by_id[i] for n in needed for i in run.found.get(n, [])][:MULTI_HOP_EVIDENCE]
        prompt = (
            f"{prompts.evidence_block(found, max_chars=800)}\n\nQuery: {task.query}\n"
            f"Placeholders: {', '.join('{' + n + '}' for n in needed)}"
        )
        try:
            query = run.ask("fill query", prompt, FilledQuery, prompts.FILL_SYSTEM).query
        except LLM_FAILURES as exc:
            query = PLACEHOLDER.sub("", task.query)
            detail["fill_error"] = str(exc)
        detail["filled_query"] = query
        return query
