"""The API client kept in the Streamlit session, and error handling for its calls."""

import streamlit as st
from client import ApiError, Client


def client() -> Client:
    if "client" not in st.session_state:
        st.session_state.client = Client()
    return st.session_state.client


def call(fn, *args, **kwargs):
    """Run an API call; show its error and stop the page instead of raising."""
    try:
        return fn(*args, **kwargs)
    except ApiError as exc:
        if exc.status == 401 and "user" in st.session_state:
            st.session_state.pop("user", None)
            st.warning("Your session ended. Log in again.")
        else:
            st.error(exc.detail)
        st.stop()
    except Exception as exc:  # API not reachable
        st.error(f"Cannot reach the API: {exc}")
        st.stop()
