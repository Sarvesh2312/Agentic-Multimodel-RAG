"""The agent trace of one answer: plan, steps, LLM calls and claim checks."""

import pandas as pd
import streamlit as st
from session import call, client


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
