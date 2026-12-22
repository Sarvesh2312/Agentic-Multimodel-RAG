"""UI pages rendered headless with a fake API client."""

from streamlit.testing.v1 import AppTest

LOGIN_SCRIPT = """
import sys
sys.path.insert(0, "ui")
import streamlit as st
from client import ApiError
import views


class FakeClient:
    token = None

    def login(self, name, password):
        if (name, password) != ("fiona", "secret-pass"):
            raise ApiError(401, "Wrong name or password.")
        return {"id": 2, "name": "fiona", "department": "finance", "is_admin": False}


st.session_state.setdefault("client", FakeClient())
if "user" in st.session_state:
    st.title("Logged in")
else:
    views.login_page()
"""


def login(name: str, password: str) -> AppTest:
    at = AppTest.from_string(LOGIN_SCRIPT, default_timeout=30)
    at.run()
    at.text_input[0].input(name)
    at.text_input[1].input(password)
    return at.button[0].click().run()


def test_wrong_password_says_so():
    at = login("fiona", "nope")
    assert [e.value for e in at.error] == ["Wrong user name or password."]
    assert not at.warning  # not "Your session ended"
    assert "user" not in at.session_state


def test_login_trims_pasted_whitespace():
    at = login(" fiona ", "secret-pass\n")
    assert [t.value for t in at.title] == ["Logged in"]


EVALUATION_SCRIPT = """
import sys
sys.path.insert(0, "ui")
import streamlit as st
import views

SUMMARY = {
    "questions": 2, "correct": 1, "citation_accuracy": 1.0, "faithfulness": 0.9,
    "refused_correctly": 1, "should_refuse": 1, "false_refusals": 0, "leaks": 0,
    "llm_calls_avg": 3, "latency_p50_s": 12.0,
}
ROW = {"split": "heldout", "kind": "text", "correct": True, "status": "answered",
       "answer": "It grew 15%.", "llm_calls": 3, "latency_ms": 9000}


class FakeClient:
    def get(self, path):
        assert path == "/evaluation"
        return {
            "feedback": {"up": 3, "down": 1},
            "e2e": {
                "questions": {"dev": 0, "heldout": 1},
                "summary": {"heldout": {"agent": SUMMARY, "baseline": SUMMARY}, "dev": {}},
                "by_kind": [
                    {"split": "heldout", "mode": m, "kind": "text", "correct": 1,
                     "questions": 1} for m in ("agent", "baseline")
                ],
                "rows": [ROW | {"id": "n01", "mode": m} for m in ("agent", "baseline")],
            },
        }


st.session_state.setdefault("client", FakeClient())
views.evaluation_page()
"""


def test_evaluation_page_shows_end_to_end_results():
    at = AppTest.from_string(EVALUATION_SCRIPT, default_timeout=30).run()
    assert not at.exception
    assert [s.value for s in at.subheader] == ["Agent vs plain RAG, end to end"]
    assert len(at.dataframe) == 3  # summary, per kind, all answers
