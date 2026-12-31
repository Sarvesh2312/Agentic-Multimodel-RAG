"""Who may add a document where, and storing an upload as a new document version."""

from fastapi import HTTPException
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.api.schemas import UploadResponse
from app.db.models import Department, Document, User
from app.ingestion.service import add_file
from app.storage.blobs import BlobStore

MAX_UPLOAD_BYTES = 50 * 1024 * 1024


def can_read(user: User, document: Document) -> bool:
    return (
        user.is_admin
        or document.department_id is None
        or document.department_id == user.department_id
    )


def readable_documents(user: User):
    """A query for the documents this user may read, by name."""
    query = select(Document).order_by(Document.name)
    if not user.is_admin:
        query = query.where(
            or_(Document.department_id.is_(None), Document.department_id == user.department_id)
        )
    return query


def upload_target(session: Session, user: User, name: str, department: str | None):
    """The department a new version of name goes to; raises when the user may not."""
    if not user.is_admin:
        own = session.get(Department, user.department_id) if user.department_id else None
        if own is None or department not in (None, own.name):
            raise HTTPException(403, "You may only upload to your own department.")
        department = own.name
    existing = session.scalar(select(Document).where(Document.name == name))
    if existing is not None:
        if not user.is_admin and existing.department_id != user.department_id:
            raise HTTPException(403, f"You may not add versions to {name!r}.")
        current = existing.department.name if existing.department else None
        if department != current:
            owner = current or "everyone"
            raise HTTPException(400, f"{name!r} belongs to {owner}; upload it there.")
    return department


def store_upload(
    session: Session,
    blobs: BlobStore,
    user: User,
    data: bytes,
    filename: str,
    name: str,
    department: str | None,
    doc_date: str | None,
    source: tuple[str, str] | None = None,
) -> UploadResponse:
    try:
        result = add_file(
            session,
            blobs,
            data,
            filename,
            document_name=name,
            department=department,
            doc_date=doc_date,
            uploaded_by=user.id,
            source=source,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    v = result.version
    return UploadResponse(
        document=v.document.name, version_id=v.id, version=v.number, created=result.created
    )
