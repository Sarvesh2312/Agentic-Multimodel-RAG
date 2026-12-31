"""The chat page: ask by typing or speaking, watch the agent's steps, rate the answer."""

import streamlit as st
from client import ApiError
from components import answer_view
from session import call, client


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
