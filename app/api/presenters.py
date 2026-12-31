"""Database rows to API responses."""

import json
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.schemas import DocumentOut, MessageOut, UserOut, VersionOut
from app.db.models import (
    Department,
    Document,
    DocumentVersion,
    Feedback,
    Job,
    Message,
    User,
    WebSource,
)


def sse(event: str, data: Any) -> str:
    """One server-sent event."""
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


def user_out(session: Session, user: User) -> UserOut:
    department = session.get(Department, user.department_id) if user.department_id else None
    return UserOut(
        id=user.id,
        name=user.name,
        department=department.name if department else None,
        is_admin=user.is_admin,
    )


def version_out(session: Session, v: DocumentVersion) -> VersionOut:
    jobs = session.scalars(select(Job).where(Job.version_id == v.id).order_by(Job.id)).all()
    return VersionOut(
        id=v.id,
        number=v.number,
        filename=v.filename,
        size=v.size,
        doc_date=v.doc_date,
        status=v.status,
        error=v.error,
        is_current=v.is_current,
        warnings=v.warnings or [],
        created_at=v.created_at,
        source_url=source.final_url if (source := session.get(WebSource, v.id)) else None,
        jobs=[
            {"kind": j.kind, "status": j.status, "attempts": j.attempts, "error": j.error}
            for j in jobs
        ],
    )


def document_out(session: Session, d: Document) -> DocumentOut:
    return DocumentOut(
        id=d.id,
        name=d.name,
        department=d.department.name if d.department else None,
        versions=[version_out(session, v) for v in d.versions],
    )


def message_out(session: Session, m: Message, user: User, *, full: bool) -> MessageOut:
    rating = session.scalar(
        select(Feedback.rating).where(Feedback.message_id == m.id, Feedback.user_id == user.id)
    )
    return MessageOut(
        id=m.id,
        conversation_id=m.conversation_id,
        question=m.question,
        standalone_question=m.standalone_question,
        mode=m.mode,
        status=m.status,
        answer=m.answer,
        created_at=m.created_at,
        feedback=rating,
        result=m.result if full else None,
    )
