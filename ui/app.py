"""Streamlit front end. Talks only to the API, as the logged-in user.

uv run streamlit run ui/app.py        (with the API running on API_URL, default port 8000)
"""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))
from views import (  # noqa: E402
    assistant_page,
    evaluation_page,
    knowledge_page,
    login_page,
    sidebar,
    trace_page,
)

st.set_page_config(
    page_title="Knowledge Assistant", page_icon=":material/neurology:", layout="wide"
)

# Navigation ----------------------------------------------------------------------------------

if "user" not in st.session_state:
    login_page()
else:
    sidebar()
    page = st.navigation(
        [
            st.Page(assistant_page, title="Assistant", icon=":material/forum:", default=True),
            st.Page(knowledge_page, title="Knowledge Base", icon=":material/folder_open:"),
            st.Page(trace_page, title="Agent Trace", icon=":material/account_tree:"),
            st.Page(evaluation_page, title="Evaluation", icon=":material/monitoring:"),
        ]
    )
    page.run()
