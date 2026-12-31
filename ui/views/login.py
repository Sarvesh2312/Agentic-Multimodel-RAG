"""Logging in and out."""

import streamlit as st
from client import ApiError
from session import client


def login_page() -> None:
    st.title("Knowledge Assistant")
    st.caption("Answers from your organisation's documents, with checked citations.")
    with st.form("login", border=True, width=420):
        name = st.text_input("User name")
        password = st.text_input("Password", type="password")
        if st.form_submit_button("Log in", type="primary"):
            try:
                st.session_state.user = client().login(name.strip(), password.strip())
            except ApiError as exc:
                message = "Wrong user name or password." if exc.status == 401 else exc.detail
                st.error(message)
                return
            except Exception as exc:  # API not reachable
                st.error(f"Cannot reach the API: {exc}")
                return
            st.rerun()


def sidebar() -> None:
    user = st.session_state.user
    with st.sidebar:
        role = "admin" if user["is_admin"] else (user["department"] or "no department")
        st.markdown(f"**{user['name']}** · {role}")
        if st.button("Log out", icon=":material/logout:"):
            try:
                client().post("/auth/logout")
            except Exception:
                pass
            st.session_state.clear()
            st.rerun()
