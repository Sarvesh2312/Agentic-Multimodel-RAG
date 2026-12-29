"""The agent: plan -> research (one step at a time) -> answer -> verify, as a LangGraph graph.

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

import json
import re
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agent import prompts
from app.agent.cache import (
    ANSWER_TTL_S,
    CACHE_VERSION,
    WEB_TTL_S,
    ResultCache,
    digest,
    normalize_question,
    prompts_fingerprint,
)
from app.agent.checks import ClaimCheck, check_claim, mixed_versions
from app.agent.evidence import Evidence, from_hit, from_image, from_sql
from app.agent.schemas import (
    PLACEHOLDER,
    Answer,
    FilledQuery,
    GeneralAnswer,
    Plan,
    SQLDraft,
    StandaloneQuestion,
    SubTask,
    Verification,
)
from app.agent.trace import Trace
from app.db.database import Database
from app.db.models import Document, DocumentVersion, User
from app.llm.provider import LLMError, LLMProvider
from app.retrieval.scope import Scope
from app.retrieval.search import Searcher
from app.retrieval.table_sql import SCHEMA_DOC, SQLRefused, TableSQL
from app.retrieval.web_search import WebResult, WebSearchError

STOPWORDS = frozenset(
    "the and for with from that this what which how did does was were are has have its "
    "their our about into than between across over under per all any".split()
)
ABSTAIN_TEXT = "I could not find enough evidence in the documents you can access to answer this."
NOWHERE_TEXT = (
    "I could not find this in the documents you can access, and could not find a reliable "
    "answer elsewhere."
)


def link_text(title: str) -> str:
    """A web page title made safe as Markdown link text: it cannot close the link or format."""
    text = re.sub(r"[\[\]<>*_`\\|#]", " ", title)
    return " ".join(text.split())[:120] or "web page"


MODELS_DOWN_TEXT = (
    "I could not find this in the documents you can access, and the AI models that answer "
    "beyond them are unavailable right now (often a used-up free-tier quota). Try again later."
)
GREETING_REPLY = (
    "Hello! I answer questions from the documents you can access, with a source for every "
    "statement. Ask me about any of them, for example a figure, a policy or a comparison."
)
THANKS_REPLY = "You're welcome! Ask me anything else about your documents."
GOODBYE_REPLY = "Goodbye! Come back any time you have a question about your documents."
GREETING = re.compile(
    r"^(hi|hello|hey|hiya|howdy|greetings|good (morning|afternoon|evening|day)|"
    r"hi there|hello there|hey there)\b[\s!.,?]*(there|team|all|everyone)?[\s!.,?]*$",
    re.IGNORECASE,
)
THANKS = re.compile(r"^(thanks|thank you|thx|ty|cheers)\b.{0,30}$", re.IGNORECASE)
GOODBYE = re.compile(r"^(bye|goodbye|see you|good night|cya)\b[\s!.,]*$", re.IGNORECASE)
MAX_CHITCHAT_WORDS = 12  # longer "chitchat" from the planner is treated as a real question


def small_talk_reply(text: str) -> str | None:
    """A canned reply for a plain greeting, thanks or goodbye; no LLM call needed."""
    text = text.strip()
    for pattern, reply in ((GREETING, GREETING_REPLY), (THANKS, THANKS_REPLY),
                           (GOODBYE, GOODBYE_REPLY)):  # fmt: skip
        if pattern.match(text):
            return reply
    return None


class BudgetExceeded(Exception):
    pass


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


@dataclass
class Run:
    """Everything one question needs: user, trace, evidence store and the LLM budget."""

    agent: "Agent"
    session: Session
    user: User
    question: str
    trace: Trace = field(default_factory=Trace)
    evidence: list[Evidence] = field(default_factory=list)
    calls: int = 0
    history: list[tuple[str, str]] = field(default_factory=list)  # earlier (question, answer)
    asked: str = ""
    tried: set[str] = field(default_factory=set)  # queries already searched
    outside: bool = False  # may answer from general knowledge and the web
    in_fallback: bool = False
    found: dict[str, list[str]] = field(default_factory=dict)  # step id -> evidence ids
    cache_key: str = ""  # answer cache key, set once the question is standalone

    def ask(self, purpose: str, prompt: str, schema: type[BaseModel], system: str):
        limits = self.agent.limits
        allowed = limits.max_llm_calls + (limits.fallback_calls if self.in_fallback else 0)
        if self.calls >= allowed:
            raise BudgetExceeded(f"limit of {allowed} LLM calls reached")
        if time.time() - self.trace.started > limits.max_seconds:
            raise BudgetExceeded(f"time limit of {limits.max_seconds:.0f}s reached")
        self.calls += 1
        start = time.perf_counter()
        try:
            value, result = self.agent.llm.structured_result(prompt, schema, system=system)
        except LLM_FAILURES as exc:
            self.trace.add_llm(purpose, None, time.perf_counter() - start, error=str(exc))
            raise
        self.trace.add_llm(purpose, result, time.perf_counter() - start)
        return value

    def add(self, items: list[Evidence]) -> list[Evidence]:
        """Store new evidence with fresh ids; return the stored items (existing ones reused)."""
        known = {e.source_key(): e for e in self.evidence}
        stored = []
        for item in items:
            step = item.subtask
            if (existing := known.get(item.source_key())) is None:
                item.id = f"E{len(self.evidence) + 1}"
                self.evidence.append(item)
                known[item.source_key()] = existing = item
            ids = self.found.setdefault(step, [])
            if existing.id not in ids:
                ids.append(existing.id)
            stored.append(existing)
        return stored

    def scope(self, *, history: bool = False, documents: list[str] | None = None) -> Scope:
        return Scope.for_user(self.session, self.user, history=history, documents=documents)


class State(TypedDict, total=False):
    run: Run
    plan: Plan
    done: list[str]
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
        self.table_sql = table_sql
        self.llm = llm
        self.limits = limits or Limits()
        self.web = web
        self.general_knowledge = general_knowledge
        self.cache = cache
        self._prompts = prompts_fingerprint()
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
        graph.add_conditional_edges(
            "cache", lambda state: END if "result" in state else "plan", ["plan", END]
        )
        graph.add_conditional_edges("plan", self._next, ["research", "answer", "chat"])
        graph.add_conditional_edges("research", self._next, ["research", "answer"])
        graph.add_conditional_edges("answer", self._after_answer, ["retry", "verify"])
        graph.add_edge("retry", "answer")
        graph.add_conditional_edges("verify", self._after_verify, ["outside", END])
        graph.add_edge("chat", END)
        graph.add_edge("outside", END)
        self.graph = graph.compile()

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
                self,
                session,
                user,
                question,
                history=list(history or []),
                asked=question,
                outside=outside,
            )
            sent = 0
            result = None
            state = {"run": run, "done": [], "retried": False}
            for update in self.graph.stream(state, stream_mode="updates"):
                for step in run.trace.steps[sent:]:
                    yield {"type": "step", "step": step_summary(step)}
                sent = len(run.trace.steps)
                for value in update.values():
                    if value and "result" in value:
                        result = value["result"]
            if result is not None and result.cached_at is None:
                self._save_answer(run, result)
            yield {"type": "result", "result": result}

    # Answer cache ------------------------------------------------------------------------

    def _answer_key(self, run: Run) -> str:
        """Same key only for the same question, asked with the same options, by users who can
        read exactly the same document versions (current and old), under the same prompts."""
        every = Scope.for_user(run.session, run.user, history=True)
        current = Scope.for_user(run.session, run.user)
        return digest(
            CACHE_VERSION,
            self._prompts,
            normalize_question(run.question),
            sorted(every.version_ids),
            sorted(current.version_ids),
            sorted(every.access) if every.access is not None else None,
            run.outside,
            self.general_knowledge,
            self.web is not None,
        )

    def _cached_answer(self, state: State) -> dict:
        run = state["run"]
        if self.cache is None or small_talk_reply(run.question) is not None:
            return {}
        with run.trace.step("answer cache") as step:
            run.cache_key = self._answer_key(run)
            hit = self.cache.get("answer", run.cache_key)
            step.detail["hit"] = hit is not None
            if hit is None:
                return {}
            data, saved = hit
            step.detail.update(saved=round(saved), source=data["source"], status=data["status"])
        return {"result": result_from_cache(data, run, saved)}

    def _save_answer(self, run: Run, result: AgentResult) -> None:
        """Keep good answers only: refusals may be a model's mistake and deserve a fresh try,
        and an answer made while a model call failed may be weaker than usual."""
        ttl = ANSWER_TTL_S.get(result.source)
        failed = any(s.error for s in run.trace.steps) or any(c.error for c in run.trace.llm_calls)
        if self.cache is None or not run.cache_key or ttl is None or failed:
            return
        if result.status not in ("answered", "partial"):
            return
        result.cache_key = run.cache_key
        data = json.loads(json.dumps(result.to_dict(), default=str))
        self.cache.put("answer", run.cache_key, data, ttl)

    def forget_answer(self, cache_key: str) -> bool:
        """Drop one saved answer, for example after a user rated it down."""
        return bool(self.cache and cache_key and self.cache.delete("answer", cache_key))

    def _web_search(self, query: str, detail: dict):
        key = normalize_question(query)
        if self.cache is not None and (hit := self.cache.get("web", key)):
            detail["cached"] = True
            return [WebResult(**r) for r in hit[0]]
        results = self.web.search(query)
        if self.cache is not None and results:
            self.cache.put("web", key, [asdict(r) for r in results], WEB_TTL_S)
        return results

    # Nodes -------------------------------------------------------------------------------

    def _contextualize(self, state: State) -> dict:
        """Rewrite a follow-up question so it stands alone; no call without history."""
        run = state["run"]
        if not run.history:
            return {}
        with run.trace.step("rewrite follow-up") as step:
            turns = run.history[-3:]
            history = "\n\n".join(f"User: {q}\nAssistant: {a[:600]}" for q, a in turns)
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
        return {}

    def _plan(self, state: State) -> dict:
        run = state["run"]
        if reply := small_talk_reply(run.asked):
            with run.trace.step("plan") as step:
                step.detail["small_talk"] = "matched a greeting, thanks or goodbye; no LLM call"
            return {"plan": Plan(question_type="chitchat", reply=reply)}
        documents = accessible_documents(run)
        with run.trace.step("plan") as step:
            prompt = f"{prompts.documents_block(documents)}\n\nQuestion: {run.question}"
            try:
                plan = run.ask("plan", prompt, Plan, prompts.PLAN_SYSTEM)
            except LLM_FAILURES as exc:
                step.detail["fallback"] = f"single text search ({exc})"
                plan = Plan(
                    question_type="lookup",
                    subtasks=[SubTask(id="S1", goal=run.question, tool="text", query=run.question)],
                )
            names = {name for name, *_ in documents}
            for task in plan.subtasks:
                unknown = [d for d in task.documents if d not in names]
                if unknown:
                    step.detail.setdefault("ignored_documents", []).extend(unknown)
                    task.documents = [d for d in task.documents if d in names]
            if plan.question_type == "chitchat" and (
                not plan.reply.strip() or len(run.question.split()) > MAX_CHITCHAT_WORDS
            ):
                plan = Plan(question_type="out_of_scope")  # a real question: search it
                step.detail["chitchat_overridden"] = True
            if not plan.subtasks and plan.question_type != "chitchat":
                # The planner judges scope from document names alone, and was wrong about
                # facts that sit in multi-year summaries or legal sections. Search anyway;
                # the answer step abstains when the evidence does not answer the question.
                step.detail["planner_said"] = plan.question_type
                plan = Plan(
                    question_type="lookup",
                    subtasks=[SubTask(id="S1", goal=run.question, tool="text", query=run.question)],
                )
            step.detail["plan"] = plan.model_dump()
        if plan.subtasks:
            with run.trace.step("search question") as step:
                hits = self.searcher.search(
                    run.session, run.question, run.scope(), k=self.limits.question_k
                )
                run.tried.add(run.question)
                stored = run.add([from_hit(h, "Q") for h in hits])
                step.detail["evidence"] = [f"{e.id} {e.document} {e.location}" for e in stored]
        return {"plan": plan}

    def _next(self, state: State) -> str:
        if state["plan"].question_type == "chitchat":
            return "chat"
        pending = [t for t in state["plan"].subtasks if t.id not in state["done"]]
        return "research" if pending else "answer"

    def _research(self, state: State) -> dict:
        run, plan, done = state["run"], state["plan"], state["done"]
        task = next(t for t in plan.subtasks if t.id not in done)
        with run.trace.step(f"research {task.id} ({task.tool})") as step:
            query = self._fill(run, task, step.detail)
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
                items, sufficient, info = self._retrieve(run, task, q, scope)
                stored = run.add(items)
                tried.append(
                    {
                        "attempt": number,
                        "query": q,
                        "documents": documents,
                        "sufficient": sufficient,
                        "evidence": [f"{e.id} {e.document} {e.location}" for e in stored],
                        **info,
                    }
                )
                run.tried.add(q)
                if sufficient:
                    break
            if task.documents and task.tool != "image":
                # A document filter is a hint: keep the best results from every document too.
                hits = self.searcher.search(
                    run.session, query, run.scope(history=task.history), k=self.limits.wide_k
                )
                stored = run.add([from_hit(h, task.id) for h in hits])
                step.detail["widened"] = [f"{e.id} {e.document} {e.location}" for e in stored]
            step.detail["attempts"] = tried
        return {"done": [*done, task.id]}

    def _answer(self, state: State) -> dict:
        run = state["run"]
        with run.trace.step("answer") as step:
            selected = select_evidence(run, self.limits.max_evidence)
            step.detail["evidence_given"] = [e.id for e in selected]
            if not selected:
                answer = Answer(status="insufficient", missing="no evidence was found")
            else:
                prompt = f"{prompts.evidence_block(selected)}\n\nQuestion: {run.question}"
                try:
                    answer = run.ask("answer", prompt, Answer, prompts.ANSWER_SYSTEM)
                except LLM_FAILURES as exc:
                    answer = Answer(status="insufficient", missing=f"the model failed: {exc}")
            step.detail["status"] = answer.status
            step.detail["claims"] = len(answer.claims)
        return {"answer": answer}

    def _after_answer(self, state: State) -> str:
        """One corrective round when the answer is incomplete and the budget allows it."""
        answer, run = state["answer"], state["run"]
        if (
            answer.status == "answered"
            or state["retried"]
            or not state["plan"].subtasks
            or run.calls >= self.limits.max_llm_calls - 1  # keep one call for verification
            or answer.missing.startswith("the model failed")
        ):
            return "verify"
        return "retry"

    def _retry(self, state: State) -> dict:
        """Search again with the plan's unused rephrasings, every document, and the gap the
        answer reported; no LLM call. The answer step then runs once more."""
        run, plan, answer = state["run"], state["plan"], state["answer"]
        with run.trace.step("corrective retrieval") as step:
            # The reported gap first, then each step's rephrasings in turn, so every side of a
            # comparison gets searched before any side is searched twice.
            per_step = [[*t.alt_queries, t.goal] for t in plan.subtasks]
            queries = [answer.missing] if answer.missing else []
            for rank in range(max(len(q) for q in per_step)):
                queries += [q[rank] for q in per_step if rank < len(q)]
            queries = [q for q in dict.fromkeys(queries) if q not in run.tried]
            queries = queries[: self.limits.retry_searches]
            history = any(t.history for t in plan.subtasks)
            searched = []
            for q in queries:
                hits = self.searcher.search(
                    run.session, q, run.scope(history=history), k=self.limits.question_k
                )
                run.tried.add(q)
                stored = run.add([from_hit(h, "R") for h in hits])
                searched.append({"query": q, "evidence": [e.id for e in stored]})
            step.detail["reason"] = f"answer was {answer.status}: {answer.missing}"
            step.detail["searches"] = searched
        return {"retried": True}

    def _chat(self, state: State) -> dict:
        run, plan = state["run"], state["plan"]
        with run.trace.step("reply") as step:
            step.detail["kind"] = "small talk"
        return {"result": self._result(run, plan.reply.strip(), "answered", "conversation", plan)}

    def _after_verify(self, state: State) -> str:
        run, result = state["run"], state["result"]
        if (
            result.status == "abstained"
            and run.outside
            and (self.general_knowledge or self.web is not None)
        ):
            return "outside"
        return END

    def _outside(self, state: State) -> dict:
        """The documents did not answer: try general knowledge, then the web."""
        run, plan, previous = state["run"], state.get("plan"), state["result"]
        run.in_fallback = True
        today = date.today().isoformat()
        general = None
        with run.trace.step("general knowledge") as step:
            if not self.general_knowledge:
                step.detail["skipped"] = "turned off in settings"
            else:
                prompt = f"Today's date: {today}\n\nQuestion: {run.question}"
                try:
                    general = run.ask("general", prompt, GeneralAnswer, prompts.GENERAL_SYSTEM)
                    step.detail.update(general.model_dump(exclude={"answer"}))
                except (BudgetExceeded, *LLM_FAILURES) as exc:
                    step.detail["skipped"] = str(exc)
        if general and general.about_private_matters:
            # Internal topics are not guessed and never sent to a web search.
            return {"result": previous}
        if (
            general
            and general.known
            and general.answer.strip()
            and not (general.needs_current_information and self.web is not None)
        ):
            result = self._result(run, general.answer.strip(), "answered", "general", plan)
            if general.needs_current_information:
                result.warnings.append(
                    "This may be out of date: it depends on recent facts, and web search is "
                    "not set up."
                )
            return {"result": result}
        if self.web is None:
            return {"result": previous}

        with run.trace.step("web search") as step:
            step.detail["query"] = run.question
            try:
                results = self._web_search(run.question, step.detail)
            except WebSearchError as exc:
                step.detail["error"] = str(exc)
                results = []
            stored = run.add([
                Evidence(id="", kind="web", subtask="W", document=r.title, version=0,
                         doc_date=None, location=r.url, url=r.url, text=r.content,
                         score=r.score)
                for r in results
            ])  # fmt: skip
            step.detail["evidence"] = [f"{e.id} {e.url}" for e in stored]
        if not stored:
            return {"result": self._result(run, NOWHERE_TEXT, "abstained", "web", plan)}
        with run.trace.step("answer (web)") as step:
            prompt = (
                f"{prompts.evidence_block(stored)}\n\nToday's date: {today}\n"
                f"Question: {run.question}"
            )
            model_failed = False
            try:
                answer = run.ask("answer", prompt, Answer, prompts.ANSWER_SYSTEM)
            except (BudgetExceeded, *LLM_FAILURES) as exc:
                model_failed = True
                answer = Answer(status="insufficient", missing=f"the model failed: {exc}")
            step.detail["status"] = answer.status
        with run.trace.step("verify (web)") as step:
            # Code checks only: every claim must cite a result whose text holds its numbers.
            result = verify_answer(run, answer, plan, use_llm=False, detail=step.detail)
        result.source = "web"
        if result.status == "abstained" and model_failed:
            # The search worked; only the model that summarises it did not. Show the pages.
            links = "\n".join(f"- [{link_text(e.document)}](<{e.url}>)" for e in stored[:5])
            result.answer = f"{MODELS_DOWN_TEXT}\n\nThese web pages may have the answer:\n{links}"
        elif result.status == "abstained":
            result.answer = NOWHERE_TEXT
        return {"result": result}

    def _result(self, run: Run, text: str, status: str, source: str, plan) -> AgentResult:
        return AgentResult(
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

    def _verify(self, state: State) -> dict:
        run, answer = state["run"], state["answer"]
        plan = state.get("plan")
        with run.trace.step("verify") as step:
            result = verify_answer(
                run,
                answer,
                plan,
                use_llm=self.limits.verify_with_llm,
                detail=step.detail,
            )
        return {"result": result}

    # Retrieval ---------------------------------------------------------------------------

    def _fill(self, run: Run, task: SubTask, detail: dict) -> str:
        needed = PLACEHOLDER.findall(task.query)
        if not needed:
            return task.query
        by_id = {e.id: e for e in run.evidence}
        found = [by_id[i] for n in needed for i in run.found.get(n, [])][:6]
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

    def _retrieve(
        self, run: Run, task: SubTask, query: str, scope: Scope
    ) -> tuple[list[Evidence], bool, dict]:
        session, limits = run.session, self.limits
        info: dict[str, Any] = {}
        if task.tool == "image":
            images = self.searcher.search_images(session, query, scope, k=limits.image_k)
            items = [image_evidence(session, hit, task.id) for hit in images]
            hits = self.searcher.search(session, query, scope, k=limits.text_k - len(items))
            items += [from_hit(h, task.id) for h in hits]
            info["images"] = len(images)
            return items, bool(images), info

        hits = self.searcher.search(session, query, scope, k=limits.text_k)
        items = [from_hit(h, task.id) for h in hits]
        coverage = term_coverage(query, items)
        info["coverage"] = round(coverage, 2)
        if task.tool == "table":
            computed = self._compute(run, task, query, scope, info)
            if computed is not None:
                return [computed, *items[:3]], True, info
        return items, coverage >= limits.sufficient_coverage, info

    def _compute(
        self, run: Run, task: SubTask, query: str, scope: Scope, info: dict
    ) -> Evidence | None:
        tables = self.searcher.search_tables(run.session, query, scope, k=self.limits.table_k)
        info["tables"] = [f"{t.table_id} {t.title!r} ({t.document})" for t in tables]
        if not tables:
            return None
        prompt = (
            f"{SCHEMA_DOC}\n\nCandidate tables:\n<document>\n{prompts.tables_block(tables)}\n"
            f"</document>\n\nStep: {task.goal}\nSearch query: {query}\n"
            f"Original question: {run.question}"
        )
        error = None
        for _ in range(2):  # one repair after a refused or empty query
            text = (
                prompt
                if error is None
                else (
                    f"{prompt}\n\nYour previous SQL:\n{info['sql'][-1]}\nIt failed: {error}\n"
                    "Fix it."
                )
            )
            try:
                draft = run.ask("write sql", text, SQLDraft, prompts.SQL_SYSTEM)
            except LLM_FAILURES as exc:
                info["sql_error"] = str(exc)
                return None
            sql = draft.sql.strip()
            if not sql:
                info["sql_declined"] = draft.reason or "no table has the item"
                return None
            info.setdefault("sql", []).append(sql)
            try:
                result = self.table_sql.run(sql, scope)
            except SQLRefused as exc:
                error = str(exc)
                info.setdefault("sql_errors", []).append(error)
                continue
            if not result.rows:
                error = "the query returned no rows; check the exact labels"
                info.setdefault("sql_errors", []).append(error)
                continue
            used = [t for t in tables if re.search(rf"\b{t.table_id}\b", sql)] or tables[:1]
            first = used[0]
            version = run.session.get(DocumentVersion, first.version_id)
            return from_sql(
                result,
                sql,
                task.id,
                " / ".join(dict.fromkeys(t.document for t in used)),
                version.number,
                first.doc_date,
                [t.title for t in used],
            )
        return None


# Shared with the baseline ------------------------------------------------------------------


def step_summary(step) -> dict[str, Any]:
    data = asdict(step)
    data["llm_calls"] = len(step.llm)
    return data


def accessible_documents(run: Run) -> list[tuple[str, int, str | None, bool]]:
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


def image_evidence(session: Session, hit, subtask: str) -> Evidence:
    version = session.get(DocumentVersion, hit.version_id)
    return from_image(hit, subtask, version.number, version.doc_date)


def key_terms(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9][a-z0-9.\-]*[a-z0-9]|[a-z0-9]", text.lower())
    return {w for w in words if (len(w) >= 3 or w.isdigit()) and w not in STOPWORDS}


def term_coverage(query: str, items: list[Evidence]) -> float:
    """Share of the query's key terms found in one of the top three items (best item)."""
    terms = key_terms(query)
    if not terms or not items:
        return 0.0
    best = 0.0
    for item in items[:3]:
        found = key_terms(f"{item.document} {item.location} {item.text}")
        best = max(best, len(terms & found) / len(terms))
    return best


def select_evidence(run: Run, limit: int) -> list[Evidence]:
    """Round-robin over steps, so every step keeps its best evidence within the limit.
    Computed (SQL) results go first in their step; an item found by two steps counts once.
    Evidence from the corrective round ("R") is chosen and shown first: the first answer
    already saw the rest and found it lacking."""
    by_id = {e.id: e for e in run.evidence}
    steps = sorted(run.found, key=lambda step: step != "R")
    groups = [
        sorted((by_id[i] for i in run.found[step]), key=lambda e: e.kind != "sql") for step in steps
    ]
    chosen: dict[str, Evidence] = {}
    while len(chosen) < limit and any(groups):
        for group in groups:
            while group and group[0].id in chosen:
                group.pop(0)
            if group and len(chosen) < limit:
                item = group.pop(0)
                chosen[item.id] = item
    retried = set(run.found.get("R", []))
    return sorted(chosen.values(), key=lambda e: (e.id not in retried, int(e.id[1:])))


def result_from_cache(data: dict, run: Run, saved: float) -> AgentResult:
    """A saved answer, given to this run: its own words and its own trace, which shows the
    hit. The saved trace is not reused, as it may hold another user's follow-up history."""
    return AgentResult(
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


MARKER = re.compile(r"\s*[\[(]\s*E\d+(?:\s*[,;]\s*E\d+)*\s*[\])]")


def strip_markers(text: str) -> str:
    """Remove evidence-id markers such as "[E7]" or "(E7, E8)" written inside a claim."""
    stripped = " ".join(MARKER.sub("", text).split())
    return stripped or text


def verify_answer(
    run: Run,
    answer: Answer,
    plan: Plan | None,
    *,
    use_llm: bool,
    detail: dict,
    mode: str = "agent",
    drop_failed: bool = True,
) -> AgentResult:
    evidence = {e.id: e for e in run.evidence}
    # Citations live in claim.evidence and are shown once at the end of each claim; markers
    # the model also wrote inside the sentence would repeat them.
    answer = answer.model_copy(
        update={
            "claims": [c.model_copy(update={"text": strip_markers(c.text)}) for c in answer.claims]
        }
    )
    checks: list[ClaimCheck] = [check_claim(c, evidence, run.question) for c in answer.claims]
    detail["code_checks"] = [
        {"claim": i + 1, "errors": c.errors, "warnings": c.warnings} for i, c in enumerate(checks)
    ]
    verdicts: dict[int, str] = {}
    warnings: list[str] = []
    relevance = "yes"  # unknown without the LLM check; code checks cannot judge it
    passing = [i for i, c in enumerate(checks) if c.ok]
    if use_llm and passing:
        cited = sorted(
            {e for i in passing for e in answer.claims[i].evidence}, key=lambda e: int(e[1:])
        )
        claims_text = "\n".join(
            f"{n}. {answer.claims[i].text} (cites {', '.join(answer.claims[i].evidence)})"
            for n, i in enumerate(passing, 1)
        )
        prompt = (
            f"{prompts.evidence_block([evidence[e] for e in cited])}\n\n"
            f"Question: {run.question}\n\nClaims:\n{claims_text}"
        )
        try:
            verification = run.ask("verify", prompt, Verification, prompts.VERIFY_SYSTEM)
            for v in verification.verdicts:
                if 1 <= v.claim <= len(passing):
                    verdicts[passing[v.claim - 1]] = v.verdict
            warnings += [f"contradiction: {c}" for c in verification.contradictions]
            relevance = verification.answers_question
            detail["answers_question"] = relevance
            if relevance != "yes":
                gap = verification.answer_gap or "the claims do not fully answer the question"
                warnings.append(f"answers the question {relevance}: {gap}")
            detail["llm_verdicts"] = [v.model_dump() for v in verification.verdicts]
        except LLM_FAILURES as exc:
            detail["llm_check"] = f"skipped: {exc}"
    elif use_llm:
        detail["llm_check"] = "skipped: no claim passed the code checks"

    question_type = plan.question_type if plan else "lookup"
    if question_type not in ("version", "comparison"):
        warnings += [f"mixes versions of {d}" for d in mixed_versions(answer.claims, evidence)]

    final = []
    for i, (claim, check) in enumerate(zip(answer.claims, checks, strict=True)):
        verdict = verdicts.get(i)
        kept = not drop_failed or (check.ok and verdict != "unsupported")
        final.append(
            FinalClaim(
                claim.text, claim.evidence, claim.quote, check.errors, check.warnings, verdict, kept
            )
        )
    kept = [c for c in final if c.kept]
    dropped = len(final) - len(kept)
    if not kept or relevance == "no":
        status = "abstained"
        text = ABSTAIN_TEXT
    else:
        weak = (
            dropped
            or answer.status != "answered"
            or relevance == "partly"
            or any(c.verdict == "partial" for c in kept)
        )
        status = "partial" if weak else "answered"
        text = " ".join(f"{c.text} [{', '.join(c.evidence)}]" for c in kept)
    detail["status"] = status
    detail["dropped_claims"] = dropped
    return AgentResult(
        question=run.question,
        asked=run.asked or run.question,
        mode=mode,
        status=status,
        answer=text,
        claims=final,
        evidence=run.evidence,
        plan=plan,
        missing=answer.missing,
        warnings=warnings,
        trace=run.trace,
    )


def answer_from(run: Run, items: list[Evidence]) -> Answer:
    prompt = f"{prompts.evidence_block(items)}\n\nQuestion: {run.question}"
    return run.ask("answer", prompt, Answer, prompts.ANSWER_SYSTEM)


__all__ = ["Agent", "AgentResult", "Limits", "Run"]
