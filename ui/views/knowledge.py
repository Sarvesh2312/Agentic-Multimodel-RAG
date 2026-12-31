"""The knowledge base: upload files, add web pages, and see every document version."""

from pathlib import Path

import pandas as pd
import streamlit as st
from session import call, client

FILE_TYPES = ["pdf", "docx", "xlsx", "pptx", "html", "htm"]
ALREADY_STORED = "This exact file is already stored; nothing changed."
PAGE_UNCHANGED = "The page has not changed since it was last added."
QUEUED = "Queued {document} version {version}. Parsing and indexing run in the background."


def knowledge_page() -> None:
    st.title("Knowledge Base")
    user = st.session_state.user
    if user["is_admin"] or user["department"]:
        upload_form(user)
        web_page_form(user)
    st.button("Refresh", icon=":material/refresh:")
    documents = call(client().get, "/documents")
    st.metric("Documents", len(documents), border=True, width=160)
    st.dataframe(pd.DataFrame(version_rows(documents)), hide_index=True, width="stretch")


# Forms -------------------------------------------------------------------------------------


def upload_form(user: dict) -> None:
    with st.expander("Upload a document", icon=":material/upload_file:"):
        with st.form("upload", clear_on_submit=True):
            file = st.file_uploader(
                "PDF, Word, Excel, PowerPoint or saved web page (HTML)", type=FILE_TYPES
            )
            name = st.text_input("Document name", help="An existing name adds a new version.")
            department = department_field(user, key="upload_department")
            doc_date = st.text_input("Date the content refers to", placeholder="2025-06-30")
            if st.form_submit_button("Upload", type="primary") and file:
                form = without_empty(
                    document_name=name or Path(file.name).stem,
                    department=department,
                    doc_date=doc_date,
                )
                result = call(client().upload, file.name, file.getvalue(), form)
                show_outcome(result, unchanged=ALREADY_STORED)


def web_page_form(user: dict) -> None:
    with st.expander("Add a web page", icon=":material/language:"):
        with st.form("add_url", clear_on_submit=True):
            url = st.text_input("Page address", placeholder="https://example.com/handbook")
            st.caption(
                "The page's main text, tables and images are stored as a snapshot. A link "
                "to a PDF, Word, Excel or PowerPoint file works too. Add the same address "
                "again to store a new version if the page changed."
            )
            name = st.text_input("Document name", help="Empty: the page's title")
            department = department_field(user, key="url_department")
            doc_date = st.text_input(
                "Date the content refers to", key="url_date", help="Empty: the page's date"
            )
            if st.form_submit_button("Add page", type="primary") and url.strip():
                body = {"url": url.strip()} | without_empty(
                    document_name=name, department=department, doc_date=doc_date
                )
                with st.spinner("Fetching the page..."):
                    result = call(client().add_url, body)
                show_outcome(result, unchanged=PAGE_UNCHANGED)


def department_field(user: dict, *, key: str) -> str | None:
    """Admins choose the department; everyone else uploads to their own."""
    if user["is_admin"]:
        return st.text_input("Department", key=key, help="Empty: every user may read it")
    st.caption(f"Visible to the {user['department']} department and admins.")
    return user["department"]


def without_empty(**fields: str | None) -> dict[str, str]:
    return {key: value for key, value in fields.items() if value}


def show_outcome(result: dict, *, unchanged: str) -> None:
    if result["created"]:
        st.success(QUEUED.format(**result))
    else:
        st.info(unchanged)


# Table -------------------------------------------------------------------------------------


def version_rows(documents: list[dict]) -> list[dict]:
    """One row per document version."""
    return [
        {
            "Document": d["name"],
            "Visible to": d["department"] or "everyone",
            "Version": v["number"],
            "Current": v["is_current"],
            "Status": v["status"],
            "Date": v["doc_date"],
            "File": v["filename"],
            "Source": v.get("source_url") or "",
            "Size (KB)": round(v["size"] / 1024),
            "Jobs": ", ".join(f"{j['kind']} {j['status']}" for j in v["jobs"]),
            "Error": v["error"] or "",
        }
        for d in documents
        for v in d["versions"]
    ]
