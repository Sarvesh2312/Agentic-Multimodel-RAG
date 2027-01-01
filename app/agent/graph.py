"""The agent, as a LangGraph state machine. This module only wires the steps together; each
step lives in its own module:

    contextualize   planner.Planner.rewrite_follow_up    follow-up -> standalone question
    cache           cache.AnswerCache                    a saved verified answer, if any
    plan            planner.Planner.plan                 at most 4 search steps
    research        researcher.Researcher.research       one step, with its tool (tools.py)
    answer          answering.safe_answer                claims citing evidence ids
    retry           researcher.Researcher.corrective_round   once, when the answer has a gap
    verify          verifier.Verifier                    code checks, then the LLM judge
    outside         fallback.BeyondDocuments             general knowledge, then the web
    chat            small_talk                           greetings, with no search

Routing by what can answer the question:
- greetings and small talk get a friendly reply, without searching;
- everything else is answered from the user's documents, with verified citations;
- only when the documents do not answer, and the user allows it (`outside=True`): the
  model's general knowledge for settled facts, else a web search for current ones. Both
  are marked in the result (`source`), so they are never mistaken for document answers.
  Questions about the user's own organization never leave the documents.

LLM calls: one plan, one SQL draft per table step (plus one repair), one query fill per
multi-hop step, one answer and one verification. Retrieval, retries, permissions and the
code checks are deterministic. Every call goes through `Run.ask`, which enforces the
per-question limits and records the trace.
"""

from collections.abc import Iterator
from dataclasses import asdict
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from app.agent.answering import model_failed, safe_answer, select_evidence
from app.agent.cache import AnswerCache, ResultCache, WebSearchCache
from app.agent.fallback import BeyondDocuments
from app.agent.planner import Planner
from app.agent.researcher import Researcher
from app.agent.result import AgentResult
from app.agent.run import Limits, Run
from app.agent.schemas import Answer, Plan
from app.agent.small_talk import small_talk_reply
from app.agent.tools import build_tools
from app.agent.verifier import Verifier
from app.db.database import Database
from app.db.models import User
from app.llm.provider import LLMProvider
from app.retrieval.search import Searcher
from app.retrieval.table_sql import TableSQL


class State(TypedDict, total=False):
    run: Run
    plan: Plan
    done: list[str]  # ids of the plan steps already researched
    answer: Answer
    retried: bool
    result: AgentResult


class Agent:
    def __init__(
        self,
        db: Database,
        searcher: Searcher,
        table_sql: TableSQL,
        llm: LLMProvider,
        limits: Limits | None = None,
        *,
        web=None,  # a web search client (TavilySearch); None disables web search
        general_knowledge: bool = True,
        cache: ResultCache | None = None,  # answer and web search cache; None turns it off
    ):
        self.db = db
        self.searcher = searcher
        self.llm = llm
        self.limits = limits or Limits()
        self.planner = Planner()
        self.researcher = Researcher(
            searcher, self.limits, build_tools(searcher, self.limits, table_sql), db
        )
        self.verifier = Verifier(use_llm=self.limits.verify_with_llm)
        self.general_knowledge = general_knowledge
        self.web = web
        self.use_cache(cache)
        self.graph = self._build_graph()

    def use_cache(self, cache: ResultCache | None) -> None:
        """Set the store for saved answers and web results; None turns caching off."""
        self.beyond = BeyondDocuments(
            general_knowledge=self.general_knowledge,
            web=WebSearchCache(self.web, cache) if self.web is not None else None,
        )
        options = (self.general_knowledge, self.web is not None)
        self.answers = AnswerCache(cache, options=options) if cache else None

    def _build_graph(self):
        graph = StateGraph(State)
        graph.add_node("contextualize", self._contextualize)
        graph.add_node("cache", self._cached_answer)
        graph.add_node("plan", self._plan)
        graph.add_node("research", self._research)
        graph.add_node("answer", self._answer)
        graph.add_node("retry", self._retry)
        graph.add_node("verify", self._verify)
        graph.add_node("chat", self._chat)
        graph.add_node("outside", self._outside)
        graph.add_edge(START, "contextualize")
        graph.add_edge("contextualize", "cache")
        graph.add_conditional_edges("cache", self._after_cache, ["plan", END])
        graph.add_conditional_edges("plan", self._next_step, ["research", "answer", "chat"])
        graph.add_conditional_edges("research", self._next_step, ["research", "answer"])
        graph.add_conditional_edges("answer", self._after_answer, ["retry", "verify"])
        graph.add_edge("retry", "answer")
        graph.add_conditional_edges("verify", self._after_verify, ["outside", END])
        graph.add_edge("chat", END)
        graph.add_edge("outside", END)
        return graph.compile()

    # Public API --------------------------------------------------------------------------

    def run(
        self,
        question: str,
        user_id: int,
        history: list[tuple[str, str]] | None = None,
        *,
        outside: bool = False,
    ) -> AgentResult:
        events = list(self.stream(question, user_id, history, outside=outside))
        return events[-1]["result"]

    def stream(
        self,
        question: str,
        user_id: int,
        history: list[tuple[str, str]] | None = None,
        *,
        outside: bool = False,
    ) -> Iterator[dict]:
        """Yield {"type": "step", "step": ...} as each trace step ends, then
        {"type": "result", "result": AgentResult}."""
        with self.db.session() as session:
            user = session.get(User, user_id)
            if user is None:
                raise ValueError(f"no user with id {user_id}")
            question = question.strip()
            run = Run(
                self.llm,
                self.limits,
                session,
                user,
                question,
                asked=question,
                history=list(history or []),
                outside=outside,
            )
            sent = 0
            result = None
            state: State = {"run": run, "done": [], "retried": False}
            for update in self.graph.stream(state, stream_mode="updates"):
                for step in run.trace.steps[sent:]:
                    yield {"type": "step", "step": step_summary(step)}
                sent = len(run.trace.steps)
                for value in update.values():
                    if value and "result" in value:
                        result = value["result"]
            if self.answers and result is not None and result.cached_at is None:
                self.answers.save(run, result)
            yield {"type": "result", "result": result}

    def forget_answer(self, cache_key: str) -> bool:
        """Drop one saved answer, for example after a user rated it down."""
        return bool(self.answers and self.answers.forget(cache_key))

    # Nodes -------------------------------------------------------------------------------

    def _contextualize(self, state: State) -> dict:
        self.planner.rewrite_follow_up(state["run"])
        return {}

    def _cached_answer(self, state: State) -> dict:
        run = state["run"]
        if self.answers is None or small_talk_reply(run.question) is not None:
            return {}
        with run.trace.step("answer cache") as step:
            run.cache_key = self.answers.key(run)
            hit = self.answers.lookup(run.cache_key)
            step.detail["hit"] = hit is not None
            if hit is None:
                return {}
            data, saved = hit
            step.detail.update(saved=round(saved), source=data["source"], status=data["status"])
        return {"result": AgentResult.from_cache(data, run, saved)}

    def _plan(self, state: State) -> dict:
        run = state["run"]
        # The safety-net search does not need the plan: run it while the planner works.
        searching = None
        if small_talk_reply(run.asked) is None:
            self.planner.find_asked_versions(run)
            searching = self.researcher.start_whole_question_search(run)
        plan = self.planner.plan(run)
        if plan.subtasks:
            self.researcher.search_whole_question(run, searching)
        return {"plan": plan}

    def _research(self, state: State) -> dict:
        task = next(t for t in state["plan"].subtasks if t.id not in state["done"])
        self.researcher.research(state["run"], task)
        return {"done": [*state["done"], task.id]}

    def _answer(self, state: State) -> dict:
        run = state["run"]
        with run.trace.step("answer") as step:
            selected = select_evidence(run, self.limits.max_evidence)
            step.detail["evidence_given"] = [e.id for e in selected]
            answer = safe_answer(run, selected)
            step.detail["status"] = answer.status
            step.detail["claims"] = len(answer.claims)
        return {"answer": answer}

    def _retry(self, state: State) -> dict:
        self.researcher.corrective_round(state["run"], state["plan"], state["answer"])
        return {"retried": True}

    def _verify(self, state: State) -> dict:
        run = state["run"]
        with run.trace.step("verify") as step:
            result = self.verifier.verify(run, state["answer"], state.get("plan"), step.detail)
        return {"result": result}

    def _chat(self, state: State) -> dict:
        run, plan = state["run"], state["plan"]
        with run.trace.step("reply") as step:
            step.detail["kind"] = "small talk"
        reply = AgentResult.plain(run, plan.reply.strip(), "answered", "conversation", plan)
        return {"result": reply}

    def _outside(self, state: State) -> dict:
        return {"result": self.beyond.answer(state["run"], state.get("plan"), state["result"])}

    # Routing -----------------------------------------------------------------------------

    @staticmethod
    def _after_cache(state: State) -> str:
        return END if "result" in state else "plan"

    @staticmethod
    def _next_step(state: State) -> str:
        if state["plan"].question_type == "chitchat":
            return "chat"
        pending = [t for t in state["plan"].subtasks if t.id not in state["done"]]
        return "research" if pending else "answer"

    def _after_answer(self, state: State) -> str:
        """One corrective round when the answer is incomplete and the budget allows it."""
        answer, run = state["answer"], state["run"]
        if (
            answer.status == "answered"
            or state["retried"]
            or not state["plan"].subtasks
            or run.calls_left() <= 1  # keep one call for verification
            or model_failed(answer)
        ):
            return "verify"
        return "retry"

    def _after_verify(self, state: State) -> str:
        if state["result"].status == "abstained" and state["run"].outside and self.beyond.available:
            return "outside"
        return END


def step_summary(step) -> dict[str, Any]:
    data = asdict(step)
    data["llm_calls"] = len(step.llm)
    return data


__all__ = ["Agent", "AgentResult", "Limits", "Run", "State"]
