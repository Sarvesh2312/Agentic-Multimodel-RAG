"""Pages of the Streamlit front end. Each talks only to the API, as the logged-in user."""

import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))
from client import ApiError, Client  # noqa: E402

# Answers not taken from the user's documents are labelled as such.
SOURCE_LABEL = {
    "general": (
        ":violet-badge[:material/psychology: General knowledge] Not from your documents and "
        "not checked against a source."
    ),
    "web": ":blue-badge[:material/public: Web search] Not from your documents; see the links.",
}
STATUS_LABEL = {
    "answered": ":green-badge[:material/check_circle: Answered]",
    "partial": ":orange-badge[:material/rule: Partial answer]",
    "abstained": ":gray-badge[:material/block: Not enough evidence]",
    "ready": ":green-badge[ready]",
    "queued": ":blue-badge[queued]",
    "failed": ":red-badge[failed]",
}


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


# Login ---------------------------------------------------------------------------------------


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


# Assistant -----------------------------------------------------------------------------------


def evidence_view(result: dict) -> None:
    cited = {e for c in result["claims"] if c["kept"] for e in c["evidence"]}
    items = [e for e in result["evidence"] if e["id"] in cited]
    if items:
        with st.expander(f"Sources ({len(items)})", icon=":material/menu_book:"):
            for e in items:
                if e["kind"] == "web":
                    st.markdown(f"**{e['id']}** · [{e['document']}]({e['url']})")
                    st.text(e["text"][:1200])
                    continue
                st.markdown(
                    f"**{e['id']}** · {e['document']} (version {e['version']}, "
                    f"{e['doc_date'] or 'undated'}) · {e['location']}"
                )
                if e["kind"] == "image" and e.get("image_id"):
                    image = call(client().get, f"/images/{e['image_id']}")
                    st.image(image, width=420)
                if e["kind"] == "sql":
                    st.code(e["sql"], language="sql")
                st.text(e["text"][:1200])
    dropped = [c for c in result["claims"] if not c["kept"]]
    if dropped:
        with st.expander(f"Removed by verification ({len(dropped)})", icon=":material/gpp_bad:"):
            for c in dropped:
                reason = ", ".join(c["errors"]) or f"judged {c['verdict']}"
                st.markdown(f"- ~~{c['text']}~~ — {reason}")
    for warning in result.get("warnings", []):
        st.caption(f":material/warning: {warning}")


def age_text(saved: float, now: float | None = None) -> str:
    """'just now', '5 minutes ago', '3 hours ago' or '2 days ago'."""
    seconds = max(0, (now if now is not None else time.time()) - float(saved))
    for unit, size in (("day", 86_400), ("hour", 3_600), ("minute", 60)):
        if seconds >= size:
            n = int(seconds // size)
            return f"{n} {unit}{'s' if n > 1 else ''} ago"
    return "just now"


def answer_view(message: dict) -> None:
    result = message["result"]
    source = result.get("source", "documents")
    if source == "conversation":  # small talk: just the reply
        st.markdown(result["answer"])
        return
    if source in SOURCE_LABEL and result["status"] != "abstained":
        st.markdown(SOURCE_LABEL[source])
    else:
        st.markdown(STATUS_LABEL.get(result["status"], result["status"]))
    if result.get("asked") and result["asked"] != result["question"]:
        st.caption(f"Understood as: {result['question']}")
    st.markdown(result["answer"])
    if result.get("missing") and result["status"] != "answered":
        st.caption(f"Not covered: {result['missing']}")
    evidence_view(result)
    if result.get("cached_at"):
        st.caption(
            f"♻️ Saved answer from {age_text(result['cached_at'])}, reused with no AI calls. "
            "Rate it down to have it worked out again next time."
        )
    totals = result["trace"]["totals"]
    left, right = st.columns([3, 1])
    left.caption(
        f"{result['mode']} · {totals['latency_ms'] / 1000:.1f} s · {totals['llm_calls']} LLM "
        f"calls · {totals['input_tokens'] + totals['output_tokens']:,} tokens"
    )
    with right:
        rating = st.feedback("thumbs", key=f"fb-{message['id']}")
        if rating is not None and st.session_state.get(f"sent-{message['id']}") != rating:
            call(
                client().post,
                f"/messages/{message['id']}/feedback",
                {"rating": 1 if rating == 1 else -1},
            )
            st.session_state[f"sent-{message['id']}"] = rating
            st.toast("Thanks for the feedback.")


def assistant_page() -> None:
    st.title("Assistant")
    conversations = call(client().get, "/conversations")
    with st.sidebar:
        st.divider()
        if st.button("New conversation", icon=":material/add_comment:", width="stretch"):
            st.session_state.conversation_id = None
            st.rerun()
        mode = st.segmented_control(
            "Pipeline",
            ["agent", "baseline"],
            default="agent",
            help="agent: plan, search, verify. baseline: one search, one answer.",
        )
        outside = st.toggle(
            "Beyond my documents",
            value=True,
            key="outside",
            help="When your documents do not answer: use the model's general knowledge for "
            "settled facts, and a web search for current ones. Such answers are labelled. "
            "Questions about your organization always stay within your documents.",
        )
        review = st.toggle(
            "Check spoken questions first",
            key="review_voice",
            help="Show the text of a spoken question so you can correct it before it is asked.",
        )
        for c in conversations[:15]:
            if st.button(c["title"][:40], key=f"c{c['id']}", width="stretch", type="tertiary"):
                st.session_state.conversation_id = c["id"]
                st.rerun()

    conversation_id = st.session_state.get("conversation_id")
    if conversation_id:
        convo = call(client().get, f"/conversations/{conversation_id}")
        for m in convo["messages"]:
            with st.chat_message("user"):
                st.markdown(m["question"])
            with st.chat_message("assistant"):
                answer_view(call(client().get, f"/messages/{m['id']}"))
    else:
        st.caption(
            "Ask about the documents you can access. Follow-up questions use the conversation."
        )

    question, heard_by = read_question(review)
    if not question:
        return
    with st.chat_message("user"):
        st.markdown(question)
        if heard_by:
            st.caption(f"Spoken, transcribed by {heard_by.split(':')[-1]}", width="content")
    with st.chat_message("assistant"):
        body = {
            "question": question,
            "conversation_id": conversation_id,
            "mode": mode or "agent",
            "outside": outside,
        }
        with st.status("Working...", expanded=True) as status:
            payload = None
            try:
                for event, data in client().stream_query(body):
                    if event == "step":
                        calls = f", {data['llm_calls']} LLM call(s)" if data["llm_calls"] else ""
                        st.write(f"{data['name']} · {data['latency_ms'] / 1000:.1f} s{calls}")
                    elif event == "result":
                        payload = data
                    elif event == "error":
                        st.error(data["detail"])
            except ApiError as exc:
                st.error(exc.detail)
            status.update(
                label="Done" if payload else "Failed",
                state="complete" if payload else "error",
                expanded=False,
            )
        if payload:
            st.session_state.conversation_id = payload["conversation_id"]
            st.session_state.last_message_id = payload["message_id"]
            answer_view({"id": payload["message_id"], "result": payload["result"]})


def read_question(review: bool) -> tuple[str | None, str | None]:
    """The question typed or spoken this run, and the speech model when it was spoken.

    The microphone in the chat box records 16 kHz audio, which the API transcribes. With
    review on, the text is shown in an editable box first instead of being asked at once."""
    draft = st.session_state.get("voice_draft")
    if draft:
        with st.form("voice_review"):
            text = st.text_area("You said", draft["text"], help="Correct it, then ask.")
            ask, discard = st.columns(2)
            asked = ask.form_submit_button("Ask", type="primary", width="stretch")
            discarded = discard.form_submit_button("Discard", width="stretch")
        if asked or discarded:
            st.session_state.pop("voice_draft")
        if asked and text.strip():
            return text.strip(), draft["model"]
        if discarded:
            st.rerun()
    value = st.chat_input(
        "Ask a question, or press the microphone to speak",
        accept_audio=True,
        audio_sample_rate=16000,
    )
    if not value:
        return None, None
    if isinstance(value, str):
        return value.strip() or None, None
    typed = (value.text or "").strip()
    if value.audio is None:
        return typed or None, None
    with st.spinner("Transcribing..."):
        try:
            heard = client().transcribe(value.audio.getvalue(), value.audio.name or "question.wav")
        except ApiError as exc:
            st.error(exc.detail)
            return None, None
    spoken = heard["text"].strip()
    if not spoken:
        st.warning("No speech was heard. Check the microphone and try again.")
        return None, None
    question = f"{typed} {spoken}" if typed else spoken
    if review:
        st.session_state.voice_draft = {"text": question, "model": heard["model"]}
        st.rerun()
    return question, heard["model"]


# Knowledge base ------------------------------------------------------------------------------


def knowledge_page() -> None:
    st.title("Knowledge Base")
    user = st.session_state.user
    can_upload = user["is_admin"] or user["department"]
    if can_upload:
        with st.expander("Upload a document", icon=":material/upload_file:"):
            with st.form("upload", clear_on_submit=True):
                file = st.file_uploader(
                    "PDF, Word, Excel, PowerPoint or saved web page (HTML)",
                    type=["pdf", "docx", "xlsx", "pptx", "html", "htm"],
                )
                name = st.text_input("Document name", help="An existing name adds a new version.")
                if user["is_admin"]:
                    department = st.text_input("Department", help="Empty: every user may read it")
                else:
                    department = user["department"]
                    st.caption(f"Visible to the {department} department and admins.")
                doc_date = st.text_input("Date the content refers to", placeholder="2025-06-30")
                if st.form_submit_button("Upload", type="primary") and file:
                    form = {"document_name": name or Path(file.name).stem}
                    if department:
                        form["department"] = department
                    if doc_date:
                        form["doc_date"] = doc_date
                    result = call(client().upload, file.name, file.getvalue(), form)
                    if result["created"]:
                        st.success(
                            f"Queued {result['document']} version {result['version']}. "
                            "Parsing and indexing run in the background."
                        )
                    else:
                        st.info("This exact file is already stored; nothing changed.")
        with st.expander("Add a web page", icon=":material/language:"):
            with st.form("add_url", clear_on_submit=True):
                url = st.text_input("Page address", placeholder="https://example.com/handbook")
                st.caption(
                    "The page's main text, tables and images are stored as a snapshot. A link "
                    "to a PDF, Word, Excel or PowerPoint file works too. Add the same address "
                    "again to store a new version if the page changed."
                )
                name = st.text_input("Document name", help="Empty: the page's title")
                if user["is_admin"]:
                    department = st.text_input(
                        "Department", key="url_department", help="Empty: every user may read it"
                    )
                else:
                    department = user["department"]
                    st.caption(f"Visible to the {department} department and admins.")
                doc_date = st.text_input(
                    "Date the content refers to", key="url_date", help="Empty: the page's date"
                )
                if st.form_submit_button("Add page", type="primary") and url.strip():
                    body = {"url": url.strip()}
                    for key, value in (
                        ("document_name", name),
                        ("department", department),
                        ("doc_date", doc_date),
                    ):
                        if value:
                            body[key] = value
                    with st.spinner("Fetching the page..."):
                        result = call(client().add_url, body)
                    if result["created"]:
                        st.success(
                            f"Queued {result['document']} version {result['version']}. "
                            "Parsing and indexing run in the background."
                        )
                    else:
                        st.info("The page has not changed since it was last added.")

    st.button("Refresh", icon=":material/refresh:")
    documents = call(client().get, "/documents")
    rows = []
    for d in documents:
        for v in d["versions"]:
            jobs = ", ".join(f"{j['kind']} {j['status']}" for j in v["jobs"])
            rows.append(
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
                    "Jobs": jobs,
                    "Error": v["error"] or "",
                }
            )
    st.metric("Documents", len(documents), border=True, width=160)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


# Trace ---------------------------------------------------------------------------------------


def trace_page() -> None:
    st.title("Agent Trace")
    conversations = call(client().get, "/conversations")
    messages = []
    for c in conversations[:20]:
        for m in call(client().get, f"/conversations/{c['id']}")["messages"]:
            messages.append(m)
    if not messages:
        st.info("Ask a question first; its trace appears here.")
        return
    messages.sort(key=lambda m: m["id"], reverse=True)
    last = st.session_state.get("last_message_id")
    index = next((i for i, m in enumerate(messages) if m["id"] == last), 0)
    chosen = st.selectbox(
        "Question",
        messages,
        index=index,
        format_func=lambda m: f"#{m['id']} [{m['mode']}] {m['question'][:90]}",
    )
    result = call(client().get, f"/messages/{chosen['id']}")["result"]
    totals = result["trace"]["totals"]
    cols = st.columns(5)
    cols[0].metric("Status", result["status"], border=True)
    cols[1].metric("Latency", f"{totals['latency_ms'] / 1000:.1f} s", border=True)
    cols[2].metric("LLM calls", totals["llm_calls"], border=True)
    cols[3].metric("Tokens", f"{totals['input_tokens'] + totals['output_tokens']:,}", border=True)
    cols[4].metric("Cost", f"${totals['cost_usd']:.4f}", border=True)

    if result.get("plan"):
        st.subheader("Plan")
        st.caption(f"Question type: {result['plan']['question_type']}")
        st.dataframe(
            pd.DataFrame(result["plan"]["subtasks"])[
                ["id", "tool", "query", "documents", "history", "depends_on"]
            ],
            hide_index=True,
            width="stretch",
        )

    st.subheader("Steps")
    steps = result["trace"]["steps"]
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Step": s["name"],
                    "Latency (ms)": s["latency_ms"],
                    "LLM calls": len(s["llm"]),
                    "Tokens": sum(c["input_tokens"] + c["output_tokens"] for c in s["llm"]),
                    "Models": ", ".join(c["target"] or "failed" for c in s["llm"]),
                    "Error": s["error"] or "",
                }
                for s in steps
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    for s in steps:
        with st.expander(s["name"]):
            st.json(s["detail"], expanded=2)
            if s["llm"]:
                st.dataframe(pd.DataFrame(s["llm"]), hide_index=True)

    st.subheader("Claims")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Kept": c["kept"],
                    "Claim": c["text"],
                    "Cites": ", ".join(c["evidence"]),
                    "Code checks": ", ".join(c["errors"]) or "pass",
                    "LLM verdict": c["verdict"] or "-",
                }
                for c in result["claims"]
            ]
        ),
        hide_index=True,
        width="stretch",
    )


# Evaluation ----------------------------------------------------------------------------------


def evaluation_page() -> None:
    st.title("Evaluation")
    data = call(client().get, "/evaluation")
    feedback = data["feedback"]
    cols = st.columns(2, width=360)
    cols[0].metric("Helpful", feedback["up"], border=True)
    cols[1].metric("Not helpful", feedback["down"], border=True)

    if "e2e" in data:
        e2e = data["e2e"]
        st.subheader("Agent vs plain RAG, end to end")
        st.caption(
            "Held-out questions were never looked at while tuning prompts. Faithfulness is "
            "judged by a different model from the one that answered."
        )
        split = st.segmented_control(
            "Question set",
            ["heldout", "dev"],
            default="heldout",
            format_func=lambda s: {"heldout": "Held-out", "dev": "Development"}[s],
        )
        split = split or "heldout"
        summary = e2e["summary"].get(split, {})
        if not summary:
            st.info("No results for this question set yet.")
        else:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Pipeline": mode,
                            "Correct": f"{s['correct']}/{s['questions']}",
                            "Citation accuracy": s["citation_accuracy"],
                            "Faithfulness": s["faithfulness"],
                            "Correct refusals": f"{s['refused_correctly']}/{s['should_refuse']}",
                            "False refusals": s["false_refusals"],
                            "Leaks": s["leaks"],
                            "LLM calls": s["llm_calls_avg"],
                            "p50 latency (s)": s["latency_p50_s"],
                        }
                        for mode, s in summary.items()
                    ]
                ),
                hide_index=True,
                column_config={
                    c: st.column_config.NumberColumn(format="percent")
                    for c in ("Citation accuracy", "Faithfulness")
                },
            )
            kinds = pd.DataFrame([k for k in e2e["by_kind"] if k["split"] == split])
            if not kinds.empty:
                kinds["score"] = kinds["correct"] / kinds["questions"]
                table = kinds.pivot(index="kind", columns="mode", values="score")
                st.dataframe(
                    table,
                    column_config={
                        c: st.column_config.NumberColumn(format="percent") for c in table.columns
                    },
                )
            rows = pd.DataFrame([r for r in e2e["rows"] if r["split"] == split])
            with st.expander(f"All answers ({len(rows)})"):
                st.dataframe(
                    rows[["id", "kind", "mode", "correct", "status", "answer"]],
                    hide_index=True,
                    width="stretch",
                )

    if "retrieval" in data:
        st.subheader("Retrieval benchmark")
        table = pd.DataFrame(data["retrieval"]["summary"]).T.reset_index(names="Mode")
        st.dataframe(
            table,
            hide_index=True,
            column_config={
                c: st.column_config.NumberColumn(format="percent")
                for c in ("recall@5", "recall@10")
            }
            | {"p50_ms": st.column_config.NumberColumn("p50 latency (ms)", format="%.0f")},
        )
