"""Pieces shared by the pages: an answer with its badge, sources and feedback buttons."""

import time

import streamlit as st
from session import call, client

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
