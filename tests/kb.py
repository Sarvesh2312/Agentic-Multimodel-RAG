"""A small knowledge base for retrieval and agent tests: finance, security and public
documents, two versions of a policy, four users and an in-memory Qdrant."""

import io

import docx
import pytest
from qdrant_client import QdrantClient
from sqlalchemy import select

from app.db.database import Database
from app.db.models import User
from app.ingestion.service import add_file, department_id_for
from app.llm.provider import FakeLLM
from app.retrieval.encoders import FakeEncoders
from app.retrieval.scope import Scope
from app.retrieval.search import Searcher
from app.storage.blobs import LocalBlobStore
from app.worker import Worker


def make_docx(*paragraphs: str) -> bytes:
    doc = docx.Document()
    for text in paragraphs:
        doc.add_paragraph(text)
    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


class KB:
    """A small knowledge base: finance, security and public documents, in-memory Qdrant."""

    def __init__(self, tmp_path, pdf_bytes, docx_bytes, xlsx_bytes):
        self.db_path = tmp_path / "app.sqlite"
        self.db = Database(f"sqlite:///{self.db_path}")
        self.blobs = LocalBlobStore(tmp_path / "blobs")
        self.client = QdrantClient(":memory:")
        self.encoders = FakeEncoders()
        self.llm = FakeLLM([])
        self.worker = Worker(
            self.db, self.blobs, lambda: self.llm, lambda: (self.client, self.encoders)
        )
        self.searcher = Searcher(self.client, self.encoders)
        files = [
            (docx_bytes, "report.docx", "Finance Report", "finance"),
            (pdf_bytes, "manual.pdf", "Infra Manual", "security"),
            (xlsx_bytes, "statements.xlsx", "Public Statements", None),
            (
                make_docx("The travel policy allows economy flights only."),
                "p1.docx",
                "Travel Policy",
                None,
            ),
            (
                make_docx("The travel policy allows business class on long flights."),
                "p2.docx",
                "Travel Policy",
                None,
            ),
        ]
        with self.db.session() as session:
            for data, filename, name, department in files:
                add_file(
                    session, self.blobs, data, filename, document_name=name, department=department
                )
                self.worker.run_until_idle(kinds=("parse",))
            for name, department, admin in [
                ("admin", None, True),
                ("fiona", "finance", False),
                ("sam", "security", False),
                ("guest", None, False),
            ]:
                session.add(
                    User(
                        name=name,
                        department_id=department_id_for(session, department),
                        is_admin=admin,
                    )
                )
            session.commit()
        self.worker.run_until_idle(kinds=("index",))

    def scope(self, session, user: str, **kwargs) -> Scope:
        return Scope.for_user(
            session, session.scalar(select(User).where(User.name == user)), **kwargs
        )


@pytest.fixture
def kb(tmp_path, pdf_bytes, docx_bytes, xlsx_bytes):
    return KB(tmp_path, pdf_bytes, docx_bytes, xlsx_bytes)
