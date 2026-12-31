"""Routing: small talk, documents, general knowledge, then web search."""

import json

import httpx
import pytest

from app.agent.fallback import MODELS_DOWN_TEXT, NOWHERE_TEXT
from app.agent.graph import Agent, Limits
from app.agent.schemas import Answer, Claim, GeneralAnswer, Plan
from app.agent.small_talk import GREETING_REPLY, small_talk_reply
from app.agent.verifier import strip_markers
from app.llm.provider import LLMError
from app.retrieval.table_sql import TableSQL
from app.retrieval.web_search import TavilySearch, WebResult, WebSearchError
from tests.test_agent import all_supported, evidence_id, scripted, text_plan, user_id
from tests.test_api import Api

NOT_IN_DOCS = Answer(status="insufficient", missing="the documents do not cover it")


class FakeWeb:
    def __init__(self, results=None, error: str | None = None):
        self.results = results if results is not None else [
            WebResult("Bank rates today", "https://news.example.com/rates",
                      "The central bank set its policy rate at 4.25% on 12 December 2026."),
        ]  # fmt: skip
        self.error = error
        self.queries: list[str] = []

    def search(self, query: str) -> list[WebResult]:
        self.queries.append(query)
        if self.error:
            raise WebSearchError(self.error)
        return self.results


def agent(kb, llm, web=None, general=True) -> Agent:
    return Agent(
        kb.db, kb.searcher, TableSQL(str(kb.db_path)), llm, Limits(), web=web,
        general_knowledge=general,
    )  # fmt: skip


def ask(kb, llm, question, *, outside=True, web=None, general=True):
    return agent(kb, llm, web, general).run(question, user_id(kb, "guest"), outside=outside)


# Small talk ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, expected",
    [
        ("hi", GREETING_REPLY),
        ("Hello!", GREETING_REPLY),
        ("good morning", GREETING_REPLY),
        ("hey there", GREETING_REPLY),
        ("thanks a lot", "You're welcome"),
        ("Thank you!", "You're welcome"),
        ("bye", "Goodbye"),
        ("hi, what was revenue in 2025?", None),
        ("highlights of the report", None),
        ("thanks to the new policy, what changed in travel limits for long flights?", None),
    ],
)
def test_plain_greetings_are_recognised_without_a_model(text, expected):
    reply = small_talk_reply(text)
    assert (reply is None) if expected is None else reply.startswith(expected)


def test_greeting_gets_a_reply_without_search_or_llm_call(kb):
    llm = scripted()  # any LLM call would fail: no handler
    result = ask(kb, llm, "hi")
    assert result.source == "conversation" and result.answer == GREETING_REPLY
    assert result.evidence == [] and llm.schemas == []


def test_planner_chitchat_reply_is_used_for_questions_about_the_assistant(kb):
    llm = scripted(Plan=Plan(question_type="chitchat", reply="I answer from your documents."))
    result = ask(kb, llm, "who are you?")
    assert result.source == "conversation" and result.answer == "I answer from your documents."
    assert llm.schemas == ["Plan"]


def test_long_question_labelled_chitchat_is_still_searched(kb):
    llm = scripted(
        Plan=Plan(question_type="chitchat", reply="Hi!"),
        Answer=NOT_IN_DOCS,
    )
    question = "can you tell me what the travel policy allows for long flights these days"
    result = ask(kb, llm, question, outside=False)
    assert result.source == "documents" and "Answer" in llm.schemas


# Beyond the documents ------------------------------------------------------------------------


def test_documents_only_by_default_abstains_as_before(kb):
    llm = scripted(Plan=text_plan("capital of France"), Answer=NOT_IN_DOCS)
    web = FakeWeb()
    result = agent(kb, llm, web).run("What is the capital of France?", user_id(kb, "guest"))
    assert result.status == "abstained" and result.source == "documents"
    assert "GeneralAnswer" not in llm.schemas and web.queries == []


def test_settled_fact_is_answered_from_general_knowledge_and_labelled(kb):
    llm = scripted(
        Plan=text_plan("capital of France"),
        Answer=NOT_IN_DOCS,
        GeneralAnswer=GeneralAnswer(
            about_private_matters=False,
            needs_current_information=False,
            known=True,
            answer="The capital of France is Paris.",
        ),  # fmt: skip
        Verification=all_supported,
    )
    web = FakeWeb()
    result = ask(kb, llm, "What is the capital of France?", web=web)
    assert result.source == "general" and result.status == "answered"
    assert result.answer == "The capital of France is Paris."
    assert web.queries == []  # no web search needed
    assert [s.name for s in result.trace.steps][-1] == "general knowledge"


def test_questions_about_the_organization_never_reach_the_web(kb):
    llm = scripted(
        Plan=text_plan("our bonus policy"),
        Answer=NOT_IN_DOCS,
        GeneralAnswer=GeneralAnswer(
            about_private_matters=True, needs_current_information=False, known=False
        ),
    )
    web = FakeWeb()
    result = ask(kb, llm, "What is our company's bonus policy?", web=web)
    assert result.status == "abstained" and result.source == "documents"
    assert web.queries == []


def web_answer(prompt):
    if "web: " not in prompt:
        return NOT_IN_DOCS  # the documents' answer step
    eid = evidence_id(prompt, "4.25%")
    return Answer(
        status="answered",
        claims=[
            Claim(text="The central bank's policy rate is 4.25%.", evidence=[eid]),
            Claim(text="It was 3.9% a year earlier.", evidence=[eid]),  # not in the result
        ],
    )


def current_question_llm():
    return scripted(
        Plan=text_plan("central bank policy rate"),
        Answer=web_answer,
        GeneralAnswer=GeneralAnswer(
            about_private_matters=False, needs_current_information=True, known=False
        ),
        Verification=all_supported,
    )


def test_current_facts_come_from_the_web_with_checked_citations(kb):
    web = FakeWeb()
    result = ask(kb, current_question_llm(), "What is the central bank rate now?", web=web)
    assert result.source == "web" and web.queries == ["What is the central bank rate now?"]
    kept = [c for c in result.claims if c.kept]
    assert [c.text for c in kept] == ["The central bank's policy rate is 4.25%."]
    dropped = [c for c in result.claims if not c.kept]
    assert dropped[0].errors == ["number_unsupported:3.9"]  # invented, so removed
    (cited,) = result.cited
    assert cited.kind == "web" and cited.url == "https://news.example.com/rates"
    assert result.status == "partial"  # one claim was removed


@pytest.mark.parametrize(
    "text, expected",
    [
        ("24K gold is ₹12,610 per gram [E7].", "24K gold is ₹12,610 per gram."),
        ("Rates: ₹12,610 [E7], ₹12,698 [E8, E9] and ₹14,717 (E11).",
         "Rates: ₹12,610, ₹12,698 and ₹14,717."),
        ("Revenue rose [E1][E2] in 2025.", "Revenue rose in 2025."),
        ("Section [E] and item [1] stay.", "Section [E] and item [1] stay."),
        ("[E3]", "[E3]"),  # never empty a claim
    ],
)  # fmt: skip
def test_evidence_markers_inside_claims_are_removed(text, expected):
    assert strip_markers(text) == expected


def test_answer_shows_each_citation_once(kb):
    def answer(prompt):
        if "web: " not in prompt:
            return NOT_IN_DOCS
        eid = evidence_id(prompt, "4.25%")
        return Answer(status="answered", claims=[
            Claim(text=f"The policy rate is 4.25% [{eid}].", evidence=[eid]),
        ])  # fmt: skip

    llm = scripted(
        Plan=text_plan("central bank policy rate"),
        Answer=answer,
        GeneralAnswer=GeneralAnswer(
            about_private_matters=False, needs_current_information=True, known=False
        ),
        Verification=all_supported,
    )
    result = ask(kb, llm, "What is the central bank rate now?", web=FakeWeb())
    (claim,) = result.claims
    assert claim.kept and claim.text == "The policy rate is 4.25%."
    assert result.answer == f"The policy rate is 4.25%. [{claim.evidence[0]}]"


def test_web_failure_or_no_results_ends_in_a_clear_refusal(kb):
    for web in (FakeWeb(error="the web search quota is used up for now"), FakeWeb(results=[])):
        result = ask(kb, current_question_llm(), "What is the central bank rate now?", web=web)
        assert result.status == "abstained" and result.answer == NOWHERE_TEXT


def test_unavailable_models_are_named_rather_than_blamed_on_the_web(kb):
    def answer(prompt):
        if "web: " not in prompt:
            return NOT_IN_DOCS
        raise LLMError("No model could answer. all quotas are used up for now")

    llm = scripted(
        Plan=text_plan("who won the final"),
        Answer=answer,
        GeneralAnswer=GeneralAnswer(
            about_private_matters=False, needs_current_information=True, known=False
        ),
        Verification=all_supported,
    )
    web = FakeWeb([
        WebResult("Final [report]](javascript:x) *live*", "https://news.example.com/final",
                  "The final was won on penalties."),
    ])  # fmt: skip
    result = ask(kb, llm, "Who won the most recent final?", web=web)
    assert result.status == "abstained" and result.answer.startswith(MODELS_DOWN_TEXT)
    # The pages found are still offered, with a title that cannot break out of the link.
    assert "- [Final report (javascript:x) live](<https://news.example.com/final>)" in (
        result.answer
    )


def test_without_web_search_a_known_but_current_answer_carries_a_warning(kb):
    llm = scripted(
        Plan=text_plan("latest python version"),
        Answer=NOT_IN_DOCS,
        GeneralAnswer=GeneralAnswer(
            about_private_matters=False,
            needs_current_information=True,
            known=True,
            answer="Python 3.14 is the latest major version I know of.",
        ),  # fmt: skip
    )
    result = ask(kb, llm, "What is the latest Python version?", web=None)
    assert result.source == "general"
    assert result.warnings and "may be out of date" in result.warnings[0]


def test_document_answers_never_fall_back(kb):
    def answer(prompt):
        eid = evidence_id(prompt, "business class")
        claim = Claim(text="The travel policy allows business class on long flights.",
                      evidence=[eid])  # fmt: skip
        return Answer(status="answered", claims=[claim])

    llm = scripted(Plan=text_plan("travel policy flights"), Answer=answer,
                   Verification=all_supported)  # fmt: skip
    web = FakeWeb()
    result = ask(kb, llm, "What does the travel policy allow?", web=web)
    assert result.source == "documents" and result.status == "answered"
    assert "GeneralAnswer" not in llm.schemas and web.queries == []


# Tavily client and API -----------------------------------------------------------------------


def test_tavily_client_sends_a_basic_search_and_reads_results():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"results": [
            {"title": "A", "url": "https://a.example/x", "content": "Alpha  text", "score": 0.9},
            {"title": "B", "url": "javascript:alert(1)", "content": "bad link"},
            {"title": "C", "url": "https://c.example", "content": ""},
        ]})  # fmt: skip

    web = TavilySearch("tvly-test", transport=httpx.MockTransport(handler))
    results = web.search("rates")
    assert [(r.title, r.url, r.content) for r in results] == [
        ("A", "https://a.example/x", "Alpha text")
    ]
    body = json.loads(seen[0].content)
    assert body["query"] == "rates" and body["search_depth"] == "basic"
    assert seen[0].headers["authorization"] == "Bearer tvly-test"


@pytest.mark.parametrize("status, message", [(401, "API key"), (429, "quota"), (500, "HTTP 500")])
def test_tavily_errors_are_readable(status, message):
    web = TavilySearch("k", transport=httpx.MockTransport(lambda r: httpx.Response(status)))
    with pytest.raises(WebSearchError, match=message):
        web.search("x")


def test_api_accepts_a_two_letter_greeting(kb):
    api = Api(kb)
    response = api.client.post(
        "/query", json={"question": "hi", "outside": True}, headers=api.login("guest")
    )
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    assert result["source"] == "conversation" and result["answer"] == GREETING_REPLY
