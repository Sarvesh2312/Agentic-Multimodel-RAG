"""Conversations, their messages, feedback on answers, and the evaluation reports."""

import json
from typing import Any

from fastapi import APIRouter
from sqlalchemy import func, select

from app.api.conversations import owned_conversation, owned_message
from app.api.dependencies import ServicesDep, SessionDep, UserDep
from app.api.presenters import message_out
from app.api.schemas import ConversationOut, FeedbackRequest, MessageOut
from app.db.models import Conversation, Feedback

router = APIRouter(tags=["conversations"])
REPORTS = ("retrieval", "e2e")


@router.get("/conversations", response_model=list[ConversationOut])
def conversations(user: UserDep, session: SessionDep) -> list[ConversationOut]:
    rows = session.scalars(
        select(Conversation).where(Conversation.user_id == user.id).order_by(Conversation.id.desc())
    )
    return [ConversationOut(id=c.id, title=c.title, created_at=c.created_at) for c in rows]


@router.get("/conversations/{conversation_id}", response_model=ConversationOut)
def conversation(conversation_id: int, user: UserDep, session: SessionDep) -> ConversationOut:
    c = owned_conversation(session, user, conversation_id)
    return ConversationOut(
        id=c.id,
        title=c.title,
        created_at=c.created_at,
        messages=[message_out(session, m, user, full=False) for m in c.messages],
    )


@router.get("/messages/{message_id}", response_model=MessageOut)
def message(message_id: int, user: UserDep, session: SessionDep) -> MessageOut:
    return message_out(session, owned_message(session, user, message_id), user, full=True)


@router.post("/messages/{message_id}/feedback", status_code=204)
def feedback(
    message_id: int,
    body: FeedbackRequest,
    user: UserDep,
    session: SessionDep,
    services: ServicesDep,
) -> None:
    message = owned_message(session, user, message_id)
    if body.rating < 0:
        # A poor answer must not be handed out again from the answer cache.
        services.agent.forget_answer((message.result or {}).get("cache_key", ""))
    record = session.scalar(
        select(Feedback).where(Feedback.message_id == message_id, Feedback.user_id == user.id)
    )
    if record is None:
        record = Feedback(message_id=message_id, user_id=user.id)
        session.add(record)
    record.rating, record.comment = body.rating, body.comment
    session.commit()


@router.get("/evaluation")
def evaluation(_user: UserDep, session: SessionDep, services: ServicesDep) -> dict[str, Any]:
    reports = {}
    for name in REPORTS:
        path = services.eval_dir / f"{name}.json"
        if path.exists():
            reports[name] = json.loads(path.read_text(encoding="utf-8"))
    ratings = dict(
        session.execute(select(Feedback.rating, func.count()).group_by(Feedback.rating)).all()
    )
    reports["feedback"] = {"up": ratings.get(1, 0), "down": ratings.get(-1, 0)}
    return reports
