"""Documents: list, upload a file, add a web page, versions and images."""

import mimetypes
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import Response

from app.api.dependencies import ServicesDep, SessionDep, UserDep, enforce_limit
from app.api.presenters import document_out, version_out
from app.api.schemas import DocumentOut, UploadResponse, UrlRequest, VersionOut
from app.api.uploads import (
    MAX_UPLOAD_BYTES,
    can_read,
    readable_documents,
    store_upload,
    upload_target,
)
from app.db.models import DocumentVersion, ImageRecord
from app.ingestion.fetch import FetchError, filename_for
from app.ingestion.web import page_info
from app.retrieval.scope import Scope, access_tag

router = APIRouter(tags=["documents"])
DATE_PATTERN = r"^\d{4}(-\d{2}(-\d{2})?)?$"


@router.get("/documents", response_model=list[DocumentOut])
def documents(user: UserDep, session: SessionDep) -> list[DocumentOut]:
    return [document_out(session, d) for d in session.scalars(readable_documents(user))]


@router.get("/versions/{version_id}", response_model=VersionOut)
def version(version_id: int, user: UserDep, session: SessionDep) -> VersionOut:
    v = session.get(DocumentVersion, version_id)
    if v is None or not can_read(user, v.document):
        raise HTTPException(404, "No such version.")
    return version_out(session, v)


@router.post("/documents", response_model=UploadResponse, status_code=201)
def upload(
    user: UserDep,
    session: SessionDep,
    services: ServicesDep,
    file: Annotated[UploadFile, File()],
    document_name: Annotated[str | None, Form()] = None,
    department: Annotated[str | None, Form()] = None,
    doc_date: Annotated[str | None, Form(pattern=DATE_PATTERN)] = None,
) -> UploadResponse:
    enforce_limit(services, "upload", user.id)
    filename = Path(file.filename or "upload").name
    name = (document_name or Path(filename).stem).strip()
    department = upload_target(session, user, name, department or None)
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"Files may be at most {MAX_UPLOAD_BYTES // 2**20} MB.")
    return store_upload(session, services.blobs, user, data, filename, name, department, doc_date)


@router.post("/documents/url", response_model=UploadResponse, status_code=201)
def add_url(
    body: UrlRequest, user: UserDep, session: SessionDep, services: ServicesDep
) -> UploadResponse:
    """Fetch a web page (or a linked PDF, Word or Excel file) and add it as a document.
    Adding the same URL again stores a new version only when the content changed."""
    enforce_limit(services, "upload", user.id)
    if not user.is_admin and not user.department_id:
        raise HTTPException(403, "You may only upload to your own department.")
    try:
        fetched = services.fetcher.page(body.url)
    except FetchError as exc:
        raise HTTPException(400, f"Could not add the page: {exc}.") from exc
    filename = filename_for(fetched.url, fetched.suffix)
    doc_date = body.doc_date
    name = (body.document_name or "").strip()
    if fetched.suffix == ".html":
        info = page_info(fetched.data)
        name = name or info.title or ""
        doc_date = doc_date or info.date
    name = name or Path(filename).stem
    department = upload_target(session, user, name, body.department or None)
    return store_upload(
        session, services.blobs, user, fetched.data, filename, name, department, doc_date,
        source=(body.url.strip(), fetched.url),
    )  # fmt: skip


@router.get("/images/{image_id}")
def image(image_id: int, user: UserDep, session: SessionDep, services: ServicesDep) -> Response:
    record = session.get(ImageRecord, image_id)
    version = session.get(DocumentVersion, record.version_id) if record else None
    scope = Scope.for_user(session, user, history=True)
    if version is None or not scope.allows(version.id, access_tag(version.document.department_id)):
        raise HTTPException(404, "No such image.")
    media = mimetypes.guess_type(record.blob_key)[0] or "application/octet-stream"
    return Response(services.blobs.get(record.blob_key), media_type=media)
