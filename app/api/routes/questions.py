"""Search, questions (plain or streamed as server-sent events) and spoken questions."""

import logging
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.responses import StreamingResponse
from qdrant_client.http.exceptions import ApiException

from app.api.conversations import open_conversation, save_message
from app.api.dependencies import ServicesDep, SessionDep, UserDep, enforce_limit
from app.api.presenters import sse
from app.api.schemas import QueryRequest, QueryResponse, TranscriptOut
from app.api.services import ApiServices
from app.api.uploads import readable_documents
from app.db.models import Conversation
from app.llm.speech import MAX_AUDIO_BYTES, SpeechError, vocabulary_prompt
from app.retrieval.scope import Scope
from app.retrieval.search import MODES

log = logging.getLogger("api")
router = APIRouter(tags=["questions"])


@router.get("/search")
def search(
    user: UserDep,
    session: SessionDep,
    services: ServicesDep,
    q: Annotated[str, Query(min_length=2, max_length=500)],
    mode: str = "hybrid",
    k: Annotated[int, Query(ge=1, le=50)] = 10,
    history: bool = False,
) -> list[dict[str, Any]]:
    if mode not in MODES:
        raise HTTPException(400, f"mode must be one of {list(MODES)}")
    enforce_limit(services, "search", user.id)
    scope = Scope.for_user(session, user, history=history)
    return [asdict(h) for h in services.searcher.search(session, q, scope, k=k, mode=mode)]


@router.post("/query", response_model=QueryResponse)
def query(
    body: QueryRequest, user: UserDep, session: SessionDep, services: ServicesDep
) -> QueryResponse:
    enforce_limit(services, "query", user.id)
    conversation, history = open_conversation(session, user, body)
    if body.mode == "agent":
        result = services.agent.run(body.question, user.id, history, outside=body.outside)
    else:
        result = services.baseline.run(body.question, user.id)
    message = save_message(session, conversation, body, result)
    return QueryResponse(
        message_id=message.id, conversation_id=conversation.id, result=message.result
    )


@router.post("/query/stream")
def query_stream(body: QueryRequest, user: UserDep, session: SessionDep, services: ServicesDep):
    """Server-sent events: one "step" per finished agent step, then "result"."""
    enforce_limit(services, "query", user.id)
    conversation, history = open_conversation(session, user, body)
    events = _answer_events(services, body, user.id, conversation.id, history)
    return StreamingResponse(events, media_type="text/event-stream")


def _answer_events(
    services: ApiServices,
    body: QueryRequest,
    user_id: int,
    conversation_id: int,
    history: list[tuple[str, str]],
) -> Iterator[str]:
    try:
        if body.mode == "agent":
            stream = services.agent.stream(body.question, user_id, history, outside=body.outside)
        else:
            result = services.baseline.run(body.question, user_id)
            stream = iter([{"type": "result", "result": result}])
        for event in stream:
            if event["type"] == "step":
                yield sse("step", event["step"])
                continue
            with services.db.session() as session:
                conversation = session.get(Conversation, conversation_id)
                message = save_message(session, conversation, body, event["result"])
                payload = {
                    "message_id": message.id,
                    "conversation_id": conversation_id,
                    "result": message.result,
                }
            yield sse("result", payload)
    except ApiException:
        log.exception("search backend error")
        yield sse("error", {"detail": "The search service is unavailable. Try again."})
    except Exception:  # report to the client instead of cutting the stream
        log.exception("query failed")
        yield sse("error", {"detail": "The question could not be answered (server error)."})


@router.post("/transcribe", response_model=TranscriptOut)
def transcribe(
    user: UserDep,
    session: SessionDep,
    services: ServicesDep,
    audio: Annotated[UploadFile, File()],
) -> TranscriptOut:
    """Turn a spoken question into text. The audio is sent to the speech model and not
    stored. Whisper is told the names of the documents this user may read."""
    enforce_limit(services, "transcribe", user.id)
    if services.transcriber is None:
        raise HTTPException(503, "Speech recognition is not configured.")
    data = audio.file.read(MAX_AUDIO_BYTES + 1)
    names = [d.name for d in session.scalars(readable_documents(user))]
    prompt = vocabulary_prompt(names)
    try:
        result = services.transcriber.transcribe(
            data, filename=Path(audio.filename or "question.wav").name, prompt=prompt
        )
    except SpeechError as exc:
        raise HTTPException(400, f"Could not transcribe: {exc}.") from exc
    return TranscriptOut(text=result.text, model=result.model, seconds=result.seconds)
