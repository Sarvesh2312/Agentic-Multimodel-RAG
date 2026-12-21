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
