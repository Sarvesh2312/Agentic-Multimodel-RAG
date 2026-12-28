import json
import re

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.agent.baseline import PlainRAG
from app.agent.graph import Agent
from app.agent.schemas import Answer, Claim, Plan, StandaloneQuestion, SubTask
from app.api import auth
from app.api.main import ApiServices, create_app
from app.api.ratelimit import RateLimiter
from app.db.models import ImageRecord, User
from app.retrieval.table_sql import TableSQL
from tests.kb import make_docx
from tests.test_agent import EVIDENCE, all_supported, scripted

PASSWORD = "correct-horse"


def plan(prompt):
    question = prompt.rsplit("Question: ", 1)[1]
    return Plan(
        question_type="lookup",
        subtasks=[SubTask(id="S1", goal=question, tool="text", query=question)],
    )


def answer(prompt):
    for eid, text in EVIDENCE.findall(prompt):
        if "travel policy" in text.lower():
            return Answer(status="answered", claims=[Claim(text=text.strip(), evidence=[eid])])
    return Answer(status="insufficient", missing="nothing relevant")


def rewrite(prompt):
    assert "User: What does the travel policy allow?" in prompt
    return StandaloneQuestion(question="What does the travel policy allow on long flights?")


class Api:
    def __init__(self, kb, limits=None):
        self.kb = kb
        self.llm = scripted(
            Plan=plan, Answer=answer, Verification=all_supported, StandaloneQuestion=rewrite
        )
        self.llm._replies *= 5
        agent = Agent(kb.db, kb.searcher, TableSQL(str(kb.db_path)), self.llm)
        services = ApiServices(
            kb.db,
            kb.blobs,
            kb.searcher,
            agent,
            PlainRAG(kb.db, kb.searcher, self.llm),
            kb.worker,
            RateLimiter(
                limits
                or {a: (1000, 60.0) for a in ("query", "search", "upload", "login", "transcribe")}
            ),
        )
        self.services = services
        self.client = TestClient(create_app(services))
        with kb.db.session() as session:
            for user in session.scalars(select(User)):
                auth.set_password(session, user, PASSWORD)

    def login(self, name: str) -> dict:
        response = self.client.post("/auth/login", json={"name": name, "password": PASSWORD})
        assert response.status_code == 200, response.text
        return {"Authorization": f"Bearer {response.json()['token']}"}


@pytest.fixture
def api(kb):
    return Api(kb)


def test_login_logout_and_me(api):
    assert api.client.get("/me").status_code == 401
    bad = api.client.post("/auth/login", json={"name": "fiona", "password": "wrong-pass"})
    assert bad.status_code == 401
    headers = api.login("fiona")
    me = api.client.get("/me", headers=headers).json()
    assert me == {"id": me["id"], "name": "fiona", "department": "finance", "is_admin": False}
    assert api.client.post("/auth/logout", headers=headers).status_code == 204
    assert api.client.get("/me", headers=headers).status_code == 401


def test_password_is_stored_hashed(api):
    with api.kb.db.session() as session:
        stored = session.execute(select(auth.Credential.password_hash)).scalars().first()
    assert stored.startswith("scrypt$") and PASSWORD not in stored
    assert auth.verify_password(PASSWORD, stored)


def test_repeated_failed_logins_are_limited(kb):
    api = Api(kb, limits={"login": (3, 300.0)})
    codes = [
        api.client.post("/auth/login", json={"name": "fiona", "password": "nope-nope"}).status_code
        for _ in range(4)
    ]
    assert codes == [401, 401, 401, 429]


def test_only_admins_manage_users(api):
    body = {"name": "dana", "password": "long-enough-1", "department": "finance"}
    assert api.client.post("/users", json=body, headers=api.login("fiona")).status_code == 403
    created = api.client.post("/users", json=body, headers=api.login("admin"))
    assert created.status_code == 201 and created.json()["department"] == "finance"
    login = api.client.post("/auth/login", json={"name": "dana", "password": "long-enough-1"})
    assert login.status_code == 200
    again = api.client.post("/users", json=body, headers=api.login("admin"))
    assert again.status_code == 409


def test_document_list_is_scoped(api):
    names = {d["name"] for d in api.client.get("/documents", headers=api.login("fiona")).json()}
    assert names == {"Finance Report", "Public Statements", "Travel Policy"}
    every = {d["name"] for d in api.client.get("/documents", headers=api.login("admin")).json()}
    assert "Infra Manual" in every


def upload(api, headers, name="Budget", department=None, data=None, filename="b.docx"):
    files = {"file": (filename, data or make_docx("The budget is 5 million."), "application/x")}
    form = {"document_name": name}
    if department is not None:
        form["department"] = department
    return api.client.post("/documents", headers=headers, files=files, data=form)


def test_upload_is_parsed_by_the_worker(api):
    headers = api.login("fiona")
    # Built once: a .docx stores the time it was written (2-second resolution), so building
    # it again can give different bytes, which rightly count as a new version.
    data = make_docx("The budget is 5 million.")
    response = upload(api, headers, data=data)
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["created"] and body["version"] == 1
    assert (
        api.client.get(f"/versions/{body['version_id']}", headers=headers).json()["status"]
        == "queued"
    )
    api.kb.worker.run_until_idle()
    version = api.client.get(f"/versions/{body['version_id']}", headers=headers).json()
    assert version["status"] == "ready" and version["is_current"]
    assert {j["kind"]: j["status"] for j in version["jobs"]} == {"parse": "done", "index": "done"}
    # Same content again: no new version.
    assert upload(api, headers, data=data).json()["created"] is False
    # Other departments cannot see it.
    assert (
        api.client.get(f"/versions/{body['version_id']}", headers=api.login("sam")).status_code
        == 404
    )


@pytest.mark.parametrize(
    "user, name, department, code",
    [
        ("fiona", "Budget", "security", 403),  # members upload only to their department
        ("fiona", "Infra Manual", None, 403),  # nor add versions to another's document
        ("fiona", "Public Statements", None, 403),  # nor change public documents
        ("guest", "Notes", None, 403),  # no department: no uploads
        ("admin", "Travel Policy", "finance", 400),  # a document keeps its department
    ],
)
def test_upload_permissions(api, user, name, department, code):
    response = upload(api, api.login(user), name=name, department=department)
    assert response.status_code == code, response.text


def test_upload_rejects_unsupported_files(api):
    response = upload(api, api.login("admin"), data=b"MZ...", filename="tool.exe")
    assert response.status_code == 400 and "unsupported" in response.json()["detail"]


def test_search_is_scoped(api):
    hits = api.client.get(
        "/search", params={"q": "PgBouncer pooling"}, headers=api.login("guest")
    ).json()
    assert hits and all(h["document"] != "Infra Manual" for h in hits)
    hits = api.client.get(
        "/search", params={"q": "PgBouncer pooling"}, headers=api.login("sam")
    ).json()
    assert hits[0]["document"] == "Infra Manual"


def test_image_access_follows_document_permissions(api):
    with api.kb.db.session() as session:
        images = session.scalars(select(ImageRecord)).all()
    infra = [i for i in images if i.page is not None]  # the PDF figure
    response = api.client.get(f"/images/{infra[0].id}", headers=api.login("sam"))
    assert response.status_code == 200 and response.headers["content-type"] == "image/png"
    assert api.client.get(f"/images/{infra[0].id}", headers=api.login("fiona")).status_code == 404


def test_query_follow_up_and_feedback(api):
    headers = api.login("guest")
    first = api.client.post(
        "/query", json={"question": "What does the travel policy allow?"}, headers=headers
    ).json()
    assert first["result"]["status"] == "answered"
    conversation_id = first["conversation_id"]

    second = api.client.post(
        "/query",
        json={"question": "And on long flights?", "conversation_id": conversation_id},
        headers=headers,
    ).json()
    result = second["result"]
    assert result["asked"] == "And on long flights?"
    assert result["question"] == "What does the travel policy allow on long flights?"
    assert result["trace"]["steps"][0]["name"] == "rewrite follow-up"

    convo = api.client.get(f"/conversations/{conversation_id}", headers=headers).json()
    assert [m["question"] for m in convo["messages"]] == [
        "What does the travel policy allow?",
        "And on long flights?",
    ]
    message_id = second["message_id"]
    for rating in (1, -1):
        response = api.client.post(
            f"/messages/{message_id}/feedback", json={"rating": rating}, headers=headers
        )
        assert response.status_code == 204
    full = api.client.get(f"/messages/{message_id}", headers=headers).json()
    assert full["feedback"] == -1 and full["result"]["trace"]["totals"]["llm_calls"] >= 2
    assert api.client.get("/evaluation", headers=headers).json()["feedback"] == {
        "up": 0,
        "down": 1,
    }
    # Another user cannot read or rate it.
    other = api.login("fiona")
    assert api.client.get(f"/conversations/{conversation_id}", headers=other).status_code == 404
    assert api.client.get(f"/messages/{message_id}", headers=other).status_code == 404
    response = api.client.post(
        f"/messages/{message_id}/feedback", json={"rating": 1}, headers=other
    )
    assert response.status_code == 404


def parse_sse(text: str) -> list[tuple[str, dict]]:
    events = []
    for block in text.strip().split("\n\n"):
        name = re.search(r"^event: (.+)$", block, re.MULTILINE).group(1)
        data = re.search(r"^data: (.+)$", block, re.MULTILINE).group(1)
        events.append((name, json.loads(data)))
    return events


def test_streamed_query_sends_steps_then_the_result(api):
    response = api.client.post(
        "/query/stream",
        json={"question": "What does the travel policy allow?"},
        headers=api.login("guest"),
    )
    assert response.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(response.text)
    names = [e[1]["name"] for e in events if e[0] == "step"]
    assert names == ["plan", "search question", "research S1 (text)", "answer", "verify"]
    kind, payload = events[-1]
    assert kind == "result" and payload["result"]["status"] == "answered"
    assert payload["message_id"] > 0


def test_baseline_mode(api):
    response = api.client.post(
        "/query",
        json={"question": "What does the travel policy allow?", "mode": "baseline"},
        headers=api.login("guest"),
    ).json()
    assert response["result"]["mode"] == "baseline"


def test_queries_are_rate_limited(kb):
    api = Api(kb, limits={"query": (2, 60.0), "login": (10, 60.0)})
    headers = api.login("guest")
    codes = [
        api.client.post("/query", json={"question": "travel policy?"}, headers=headers).status_code
        for _ in range(3)
    ]
    assert codes == [200, 200, 429]


def _search_down(*_args, **_kwargs):
    from qdrant_client.http.exceptions import ResponseHandlingException

    raise ResponseHandlingException(ConnectionError("connection refused"))


def test_search_backend_down_returns_503(api, monkeypatch):
    headers = api.login("guest")
    monkeypatch.setattr(api.kb.searcher, "search", _search_down)
    response = api.client.get("/search", params={"q": "travel policy"}, headers=headers)
    assert response.status_code == 503
    assert "unavailable" in response.json()["detail"]
    assert "connection refused" not in response.text  # no internals leak to the client


def test_stream_reports_errors_without_internals(api, monkeypatch):
    headers = api.login("guest")

    def broken(*_args, **_kwargs):
        yield from ()
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(Agent, "stream", broken)
    response = api.client.post(
        "/query/stream", json={"question": "travel policy?"}, headers=headers
    )
    kind, payload = parse_sse(response.text)[-1]
    assert kind == "error" and "server error" in payload["detail"]
    assert "secret internal detail" not in response.text
