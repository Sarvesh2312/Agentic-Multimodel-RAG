"""Accept uploads and fetched pages: store the file, detect unchanged content, create
versions and jobs."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Department, Document, DocumentVersion, Job, WebSource
from app.ingestion.parsers import PARSERS
from app.ingestion.web import content_digest
from app.storage.blobs import BlobStore


@dataclass
class AddResult:
    version: DocumentVersion
    created: bool  # False when the content equals an existing version of the document


def add_file(
    session: Session,
    blobs: BlobStore,
    data: bytes,
    filename: str,
    *,
    document_name: str | None = None,
    department: str | None = None,
    doc_date: str | None = None,
    uploaded_by: int | None = None,
    source: tuple[str, str] | None = None,  # (url typed, url after redirects) for web pages
) -> AddResult:
    suffix = Path(filename).suffix.lower()
    if suffix not in PARSERS:
        raise ValueError(f"unsupported file type {suffix or filename!r}; use {sorted(PARSERS)}")
    if not data:
        raise ValueError("file is empty")
    name = (document_name or Path(filename).stem).strip()
    # A web page counts as unchanged when its extracted content is: ads, tracking code and
    # timestamps differ on every load. Other files compare byte for byte.
    digest = content_digest(data) if PARSERS[suffix] == "html" else hashlib.sha256(data).hexdigest()

    document = session.scalar(select(Document).where(Document.name == name))
    if document is None:
        document = Document(name=name, department_id=department_id_for(session, department))
        session.add(document)
        session.flush()
    else:
        # Content identical to any existing version is not stored again.
        for existing in reversed(document.versions):
            if existing.sha256 == digest and existing.status != "failed":
                return AddResult(existing, False)

    number = (document.versions[-1].number + 1) if document.versions else 1
    version = DocumentVersion(
        document=document,
        number=number,
        filename=Path(filename).name,
        size=len(data),
        sha256=digest,
        blob_key=blobs.put(data, suffix.lstrip(".")),
        doc_date=doc_date,
        uploaded_by=uploaded_by,
    )
    session.add(version)
    session.flush()
    if source:
        session.add(WebSource(version_id=version.id, url=source[0], final_url=source[1]))
    session.add(Job(version_id=version.id, kind="parse"))
    session.commit()
    return AddResult(version, True)


def department_id_for(session: Session, name: str | None) -> int | None:
    if not name:
        return None
    department = session.scalar(select(Department).where(Department.name == name))
    if department is None:
        department = Department(name=name)
        session.add(department)
        session.flush()
    return department.id
