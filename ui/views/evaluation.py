"""Benchmark results and user feedback."""

import pandas as pd
import streamlit as st
from session import call, client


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
