"""Beyond the documents: when they do not answer and the user allows it, the model's general
knowledge for settled facts, else a web search for current ones (Chain of Responsibility).

Questions about the user's own organization stop here: they are never guessed and never
sent to a web search.
"""

import re
from datetime import date

from app.agent import prompts
from app.agent.answering import model_failed, safe_answer
from app.agent.cache import WebSearchCache
from app.agent.evidence import Evidence
from app.agent.result import AgentResult
from app.agent.run import LLM_FAILURES, Run
from app.agent.schemas import GeneralAnswer, Plan
from app.agent.verifier import Verifier
from app.retrieval.web_search import WebSearchError

NOWHERE_TEXT = (
    "I could not find this in the documents you can access, and could not find a reliable "
    "answer elsewhere."
)
MODELS_DOWN_TEXT = (
    "I could not find this in the documents you can access, and the AI models that answer "
    "beyond them are unavailable right now (often a used-up free-tier quota). Try again later."
)
OUT_OF_DATE_WARNING = (
    "This may be out of date: it depends on recent facts, and web search is not set up."
)
LINKS_SHOWN = 5


def link_text(title: str) -> str:
    """A web page title made safe as Markdown link text: it cannot close the link or format."""
    text = re.sub(r"[\[\]<>*_`\\|#]", " ", title)
    return " ".join(text.split())[:120] or "web page"


class BeyondDocuments:
    def __init__(self, *, general_knowledge: bool, web: WebSearchCache | None):
        self.general_knowledge = general_knowledge
        self.web = web  # None when web search is not set up

    @property
    def available(self) -> bool:
        return self.general_knowledge or self.web is not None

    def answer(self, run: Run, plan: Plan | None, refusal: AgentResult) -> AgentResult:
        """General knowledge first, then the web; the documents' refusal when neither may."""
        run.in_fallback = True
        today = date.today().isoformat()
        general = self._general_knowledge(run, today)
        if general and general.about_private_matters:
            return refusal
        if general and general.known and general.answer.strip():
            if not general.needs_current_information:
                return AgentResult.plain(run, general.answer.strip(), "answered", "general", plan)
            if self.web is None:
                result = AgentResult.plain(run, general.answer.strip(), "answered", "general", plan)
                result.warnings.append(OUT_OF_DATE_WARNING)
                return result
        if self.web is None:
            return refusal
        return self._web_answer(run, plan, today)

    def _general_knowledge(self, run: Run, today: str) -> GeneralAnswer | None:
        with run.trace.step("general knowledge") as step:
            if not self.general_knowledge:
                step.detail["skipped"] = "turned off in settings"
                return None
            prompt = f"Today's date: {today}\n\nQuestion: {run.question}"
            try:
                general = run.ask("general", prompt, GeneralAnswer, prompts.GENERAL_SYSTEM)
            except LLM_FAILURES as exc:
                step.detail["skipped"] = str(exc)
                return None
            step.detail.update(general.model_dump(exclude={"answer"}))
            return general

    def _web_answer(self, run: Run, plan: Plan | None, today: str) -> AgentResult:
        with run.trace.step("web search") as step:
            step.detail["query"] = run.question
            try:
                results = self.web.search(run.question, step.detail)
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
            return AgentResult.plain(run, NOWHERE_TEXT, "abstained", "web", plan)
        with run.trace.step("answer (web)") as step:
            answer = safe_answer(run, stored, today=today)
            step.detail["status"] = answer.status
        with run.trace.step("verify (web)") as step:
            # Code checks only: every claim must cite a result whose text holds its numbers.
            result = Verifier(use_llm=False).verify(run, answer, plan, step.detail)
        result.source = "web"
        if result.status == "abstained" and model_failed(answer):
            # The search worked; only the model that summarises it did not. Show the pages.
            links = "\n".join(
                f"- [{link_text(e.document)}](<{e.url}>)" for e in stored[:LINKS_SHOWN]
            )
            result.answer = f"{MODELS_DOWN_TEXT}\n\nThese web pages may have the answer:\n{links}"
        elif result.status == "abstained":
            result.answer = NOWHERE_TEXT
        return result
