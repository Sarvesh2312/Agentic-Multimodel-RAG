"""Relational schema: documents and versions, parsed content, access control and jobs."""

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, ForeignKey, Index, String, UniqueConstraint
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


class Base(DeclarativeBase):
    type_annotation_map = {dict[str, Any]: JSON, list[str]: JSON}


class Department(Base):
    __tablename__ = "departments"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(100), unique=True)


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(100), unique=True)
    department_id: Mapped[int | None] = mapped_column(ForeignKey("departments.id"))
    is_admin: Mapped[bool] = mapped_column(default=False)


class Document(Base):
    """A logical document; each upload of new content is a new version."""

    __tablename__ = "documents"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(300), unique=True)
    # None means every user may read it; otherwise only that department and admins.
    department_id: Mapped[int | None] = mapped_column(ForeignKey("departments.id"))
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    versions: Mapped[list["DocumentVersion"]] = relationship(
        back_populates="document", order_by="DocumentVersion.number"
    )
    department: Mapped[Department | None] = relationship()


class DocumentVersion(Base):
    __tablename__ = "document_versions"
    __table_args__ = (UniqueConstraint("document_id", "number"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("documents.id"))
    number: Mapped[int]
    filename: Mapped[str] = mapped_column(String(300))
    size: Mapped[int]
    sha256: Mapped[str] = mapped_column(String(64), index=True)
    blob_key: Mapped[str] = mapped_column(String(200))
    # Date the content refers to (e.g. "2025" or "2025-06-30"); used for temporal checks.
    doc_date: Mapped[str | None] = mapped_column(String(20))
    status: Mapped[str] = mapped_column(String(20), default="queued")  # queued/ready/failed
    error: Mapped[str | None]
    # The version search uses by default. Only flips once the new version is parsed.
    is_current: Mapped[bool] = mapped_column(default=False)
    page_count: Mapped[int | None]
    warnings: Mapped[list[str]] = mapped_column(default=list)
    uploaded_by: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    document: Mapped[Document] = relationship(back_populates="versions")


class TableRecord(Base):
    __tablename__ = "tables"
    id: Mapped[int] = mapped_column(primary_key=True)
    version_id: Mapped[int] = mapped_column(ForeignKey("document_versions.id"), index=True)
    ordinal: Mapped[int]
    kind: Mapped[str] = mapped_column(String(10))  # numeric / text
    title: Mapped[str]
    notes: Mapped[list[str]] = mapped_column(default=list)
    columns: Mapped[list[str]] = mapped_column(default=list)
    section: Mapped[list[str]] = mapped_column(default=list)
    page_start: Mapped[int | None]
    page_end: Mapped[int | None]
    row_count: Mapped[int]


class TableCell(Base):
    """One value of a table in long format, so all tables share one queryable layout."""

    __tablename__ = "table_cells"
    __table_args__ = (Index("ix_cells_table_row", "table_id", "row_index"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    table_id: Mapped[int] = mapped_column(ForeignKey("tables.id"))
    version_id: Mapped[int] = mapped_column(ForeignKey("document_versions.id"), index=True)
    row_index: Mapped[int]
    col_index: Mapped[int]
    row_label: Mapped[str]
    column_label: Mapped[str]
    value_text: Mapped[str]
    value_num: Mapped[float | None]


class ImageRecord(Base):
    __tablename__ = "images"
    id: Mapped[int] = mapped_column(primary_key=True)
    version_id: Mapped[int] = mapped_column(ForeignKey("document_versions.id"), index=True)
    ordinal: Mapped[int]
    page: Mapped[int | None]
    blob_key: Mapped[str] = mapped_column(String(200))
    sha256: Mapped[str] = mapped_column(String(64))
    width: Mapped[int]
    height: Mapped[int]
    section: Mapped[list[str]] = mapped_column(default=list)
    caption_hint: Mapped[str | None]  # e.g. the "Figure 3: ..." line printed near it
    is_page_scan: Mapped[bool] = mapped_column(default=False)
    # pending / captioned / decorative / skipped
    status: Mapped[str] = mapped_column(String(20), default="pending")
    kind: Mapped[str | None] = mapped_column(String(20))
    caption: Mapped[str | None]
    text_in_image: Mapped[str | None]


class Chunk(Base):
    __tablename__ = "chunks"
    __table_args__ = (UniqueConstraint("version_id", "ordinal"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    version_id: Mapped[int] = mapped_column(ForeignKey("document_versions.id"), index=True)
    ordinal: Mapped[int]
    kind: Mapped[str] = mapped_column(String(10))  # text / table / image
    text: Mapped[str]
    # Document, date and section, prepended to the text when embedding.
    context: Mapped[str]
    section: Mapped[list[str]] = mapped_column(default=list)
    page_start: Mapped[int | None]
    page_end: Mapped[int | None]
    table_id: Mapped[int | None] = mapped_column(ForeignKey("tables.id"))
    image_id: Mapped[int | None] = mapped_column(ForeignKey("images.id"))


class Job(Base):
    __tablename__ = "jobs"
    __table_args__ = (Index("ix_jobs_claim", "status", "run_after"),)
    id: Mapped[int] = mapped_column(primary_key=True)
    version_id: Mapped[int] = mapped_column(ForeignKey("document_versions.id"), index=True)
    kind: Mapped[str] = mapped_column(String(20))  # parse / caption
    status: Mapped[str] = mapped_column(String(20), default="queued")  # queued/running/done/failed
    attempts: Mapped[int] = mapped_column(default=0)
    max_attempts: Mapped[int] = mapped_column(default=3)
    run_after: Mapped[datetime] = mapped_column(default=utcnow)
    started_at: Mapped[datetime | None]
    finished_at: Mapped[datetime | None]
    error: Mapped[str | None]
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
