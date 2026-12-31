"""The pages of the Streamlit front end, one module each. Every page talks only to the API,
as the logged-in user."""

from views.assistant import assistant_page
from views.evaluation import evaluation_page
from views.knowledge import knowledge_page
from views.login import login_page, sidebar
from views.trace import trace_page

__all__ = [
    "assistant_page",
    "evaluation_page",
    "knowledge_page",
    "login_page",
    "sidebar",
    "trace_page",
]
