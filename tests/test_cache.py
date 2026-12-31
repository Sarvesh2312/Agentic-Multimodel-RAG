"""Answer and web search caches: reuse only what is safe to reuse."""

import pytest
from sqlalchemy import select

from app.agent.cache import ResultCache, normalize_question
from app.agent.graph import Agent, Limits
from app.agent.schemas import Answer, Claim, GeneralAnswer
from app.db.models import Document, DocumentVersion
from app.llm.provider import LLMError
from app.retrieval.table_sql import TableSQL
from tests.test_agent import all_supported, evidence_id, scripted, text_plan, user_id
from tests.test_api import Api
from tests.test_routing import NOT_IN_DOCS, FakeWeb, current_question_llm

QUESTION = "What class may staff fly on long flights?"


def travel_answer(prompt):
    eid = evidence_id(prompt, "business class")
    return Answer(
        status="answered",
        claims=[Claim(text="Business class is allowed on long flights.", evidence=[eid])],
    )


def travel_llm():
    return scripted(
        Plan=text_plan("travel class long flights"),
        Answer=travel_answer,
        Verification=all_supported,
    )


def make(kb, llm, cache, web=None):
    return Agent(
        kb.db, kb.searcher, TableSQL(str(kb.db_path)), llm, Limits(), web=web, cache=cache
    )  # fmt: skip


@pytest.fixture
def cache():
    store = ResultCache(":memory:")
    yield store
    store.close()


# Question matching ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "a, b",
    [
        ("What was revenue in FY2025?", "what was revenue in fy2025"),
        ("What   was revenue in FY2025 ?", "What was revenue in FY2025?"),
        ("Please list the CSF 2.0 functions.", "list the CSF 2.0 functions"),
        ("What’s Microsoft’s revenue?", "What's Microsoft's revenue?"),
    ],
)
def test_wording_that_cannot_change_the_answer_matches(a, b):
    assert normalize_question(a) == normalize_question(b)


@pytest.mark.parametrize(
    "a, b",
    [
        ("What was revenue in FY2025?", "What was revenue in FY2024?"),
        ("What are the functions of CSF 2.0?", "What are the functions of CSF 1.1?"),
        ("Which costs are covered?", "Which costs are not covered?"),
        ("Revenue growth in %?", "Revenue growth in $?"),
    ],
)
def test_wording_that_changes_the_answer_never_matches(a, b):
    assert normalize_question(a) != normalize_question(b)


# The store ---------------------------------------------------------------------------------


def test_store_expires_deletes_and_counts(cache):
    cache.put("answer", "k", {"x": 1}, ttl_s=60)
    cache.put("web", "q", [1, 2], ttl_s=0)  # already expired
    assert cache.get("answer", "k")[0] == {"x": 1}
    assert cache.get("web", "q") is None
    assert cache.stats() == {"answer": 1}
    assert cache.delete("answer", "k") and cache.get("answer", "k") is None
    cache.put("answer", "a", 1, 60)
    cache.put("web", "b", 2, 60)
    assert cache.clear("web") == 1 and cache.stats() == {"answer": 1}


# Answer cache ------------------------------------------------------------------------------


def test_repeated_question_is_answered_with_no_llm_call(kb, cache):
    llm = travel_llm()
    agent = make(kb, llm, cache)
    first = agent.run(QUESTION, user_id(kb, "guest"))
    calls = len(llm.prompts)
    assert first.status == "answered" and first.cached_at is None and calls >= 2

    again = agent.run("what class may staff fly on long flights", user_id(kb, "guest"))
    assert len(llm.prompts) == calls  # nothing sent to the model
    assert again.cached_at is not None and again.answer == first.answer
    assert [c.text for c in again.claims] == [c.text for c in first.claims]
    assert [e.text for e in again.cited] == [e.text for e in first.cited]
    assert again.asked == "what class may staff fly on long flights"  # this user's words
    assert [s.name for s in again.trace.steps] == ["answer cache"]
    assert again.trace.steps[0].detail["hit"] is True


def test_users_who_read_different_documents_never_share_answers(kb, cache):
    llm = travel_llm()
    agent = make(kb, llm, cache)
    agent.run(QUESTION, user_id(kb, "guest"))
    calls = len(llm.prompts)
    other = agent.run(QUESTION, user_id(kb, "fiona"))  # finance sees more documents
    assert other.cached_at is None and len(llm.prompts) > calls
    # The same user again reads the same documents: now it is a hit.
    calls = len(llm.prompts)
    assert agent.run(QUESTION, user_id(kb, "fiona")).cached_at is not None
    assert len(llm.prompts) == calls


def test_a_change_to_the_documents_ends_saved_answers(kb, cache):
    llm = travel_llm()
    agent = make(kb, llm, cache)
    agent.run(QUESTION, user_id(kb, "guest"))
    with kb.db.session() as session:
        finance = session.scalars(
            select(DocumentVersion).join(Document).where(Document.department_id.is_not(None))
        ).first()
        finance.status = "processing"  # a document the guest cannot read
        session.commit()
    assert agent.run(QUESTION, user_id(kb, "guest")).cached_at is not None  # still valid

    with kb.db.session() as session:
        public = session.scalars(
            select(DocumentVersion).join(Document).where(Document.name == "Travel Policy")
        ).first()
        public.status = "processing"  # as when a version is replaced or re-indexed
        session.commit()
    assert agent.run(QUESTION, user_id(kb, "guest")).cached_at is None


def test_documents_only_and_beyond_documents_are_cached_apart(kb, cache):
    agent = make(kb, travel_llm(), cache)
    agent.run(QUESTION, user_id(kb, "guest"))
    assert agent.run(QUESTION, user_id(kb, "guest"), outside=True).cached_at is None


def test_refusals_are_not_saved(kb, cache):
    llm = scripted(Plan=text_plan("capital of France"), Answer=NOT_IN_DOCS)
    agent = make(kb, llm, cache)
    first = agent.run("What is the capital of France?", user_id(kb, "guest"))
    assert first.status == "abstained"
    assert agent.run("What is the capital of France?", user_id(kb, "guest")).cached_at is None
    assert cache.stats() == {}


def test_answers_made_while_a_model_call_failed_are_not_saved(kb, cache):
    def failing_verify(prompt):
        raise LLMError("No model could answer. all quotas are used up for now")

    llm = scripted(
        Plan=text_plan("travel class long flights"),
        Answer=travel_answer,
        Verification=failing_verify,
    )
    result = make(kb, llm, cache).run(QUESTION, user_id(kb, "guest"))
    assert result.status in ("answered", "partial")  # code checks still passed
    assert cache.stats() == {}


def test_greetings_skip_the_cache(kb, cache):
    result = make(kb, scripted(), cache).run("hi", user_id(kb, "guest"))
    assert result.source == "conversation"
    assert "answer cache" not in [s.name for s in result.trace.steps]


def test_general_knowledge_answers_are_saved_for_a_week(kb, cache):
    llm = scripted(
        Plan=text_plan("capital of France"),
        Answer=NOT_IN_DOCS,
        GeneralAnswer=GeneralAnswer(
            about_private_matters=False,
            needs_current_information=False,
            known=True,
            answer="The capital of France is Paris.",
        ),
    )
    agent = make(kb, llm, cache)
    agent.run("What is the capital of France?", user_id(kb, "guest"), outside=True)
    again = agent.run("what is the capital of france", user_id(kb, "guest"), outside=True)
    assert again.source == "general" and again.cached_at is not None
    created, expires = cache._db.execute("SELECT created, expires FROM entries").fetchone()
    assert round((expires - created) / 86_400) == 7


# Web search cache --------------------------------------------------------------------------


def test_web_answers_are_saved_for_an_hour_and_searches_reused(kb, cache):
    web = FakeWeb()
    agent = make(kb, current_question_llm(), cache, web=web)
    question = "What is the central bank rate now?"
    first = agent.run(question, user_id(kb, "guest"), outside=True)
    assert first.source == "web" and web.queries == [question]
    created, expires = cache._db.execute(
        "SELECT created, expires FROM entries WHERE namespace = 'answer'"
    ).fetchone()
    assert round(expires - created) == 3_600

    cache.clear("answer")  # the answer is gone, the search results are not
    second = agent.run(question, user_id(kb, "guest"), outside=True)
    assert second.source == "web" and second.cached_at is None
    assert web.queries == [question]  # no second search
    step = next(s for s in second.trace.steps if s.name == "web search")
    assert step.detail["cached"] is True


# Feedback ----------------------------------------------------------------------------------


def test_rating_an_answer_down_removes_it_from_the_cache(kb, cache):
    api = Api(kb)
    api.services.agent.use_cache(cache)
    headers = api.login("fiona")
    body = {"question": "What was total revenue in fiscal year 2025?"}
    first = api.client.post("/query", json=body, headers=headers).json()
    second = api.client.post("/query", json=body, headers=headers).json()
    assert second["result"]["cached_at"] is not None
    assert cache.stats() == {"answer": 1}

    response = api.client.post(
        f"/messages/{second['message_id']}/feedback", json={"rating": -1}, headers=headers
    )
    assert response.status_code == 204 and cache.stats() == {}
    third = api.client.post("/query", json=body, headers=headers).json()
    assert third["result"]["cached_at"] is None
    assert first["result"]["answer"] == third["result"]["answer"]
