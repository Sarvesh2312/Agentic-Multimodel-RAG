"""Conversations and their messages: ownership checks, history for follow-ups, saving."""

import json

from fastapi import HTTPException
from sqlalchemy.orm import Session

from app.agent.result import AgentResult
from app.api.schemas import QueryRequest
from app.db.models import Conversation, Message, User

HISTORY_TURNS = 3  # earlier turns given to the agent for a follow-up question


def owned_conversation(session: Session, user: User, conversation_id: int) -> Conversation:
    c = session.get(Conversation, conversation_id)
    if c is None or c.user_id != user.id:
        raise HTTPException(404, "No such conversation.")
    return c


def owned_message(session: Session, user: User, message_id: int) -> Message:
    m = session.get(Message, message_id)
    if m is None:
        raise HTTPException(404, "No such message.")
    owned_conversation(session, user, m.conversation_id)
    return m


def open_conversation(
    session: Session, user: User, body: QueryRequest
) -> tuple[Conversation, list[tuple[str, str]]]:
    """The conversation a question belongs to (new if none), and its recent turns."""
    if body.conversation_id is None:
        conversation = Conversation(user_id=user.id, title=body.question[:200])
        session.add(conversation)
        session.commit()
        return conversation, []
    conversation = owned_conversation(session, user, body.conversation_id)
    turns = [(m.standalone_question, m.answer) for m in conversation.messages]
    return conversation, turns[-HISTORY_TURNS:]


def save_message(
    session: Session, conversation: Conversation, body: QueryRequest, result: AgentResult
) -> Message:
    message = Message(
        conversation_id=conversation.id,
        question=body.question,
        standalone_question=result.question,
        mode=body.mode,
        status=result.status,
        answer=result.answer,
        result=json.loads(json.dumps(result.to_dict(), default=str)),
    )
    session.add(message)
    session.commit()
    return message
