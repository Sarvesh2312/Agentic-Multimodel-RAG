import io

import docx
import pytest
from qdrant_client import QdrantClient
from sqlalchemy import select, update

from app.db.database import Database
from app.db.models import Chunk, Department, Document, Job, User
from app.ingestion.pipeline import ImageDescription
from app.ingestion.service import _department_id, add_file
from app.llm.provider import FakeLLM
from app.retrieval.encoders import FakeEncoders
from app.retrieval.index import CHUNKS, IMAGES, sync_version
from app.retrieval.scope import Scope
from app.retrieval.search import MODES, Searcher
from app.retrieval.table_sql import SQLRefused, TableSQL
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
                        name=name, department_id=_department_id(session, department), is_admin=admin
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


def point_count(kb, collection=CHUNKS):
    return kb.client.count(collection).count


def test_index_holds_every_chunk_and_sync_is_incremental(kb):
    with kb.db.session() as session:
        chunks = session.scalars(select(Chunk)).all()
        assert point_count(kb) == len(chunks)
        version_id = chunks[0].version_id
        again = sync_version(session, kb.client, kb.encoders, kb.blobs, version_id)
        assert (again.added, again.removed) == (0, 0)
        # Re-parsing gives the chunks new ids; the next sync replaces the old points.
        session.add(Job(version_id=version_id, kind="parse"))
        session.commit()
    kb.worker.run_until_idle(kinds=("parse", "index"))
    with kb.db.session() as session:
        ids = set(session.scalars(select(Chunk.id)).all())
    stored = {int(p.id) for p in kb.client.scroll(CHUNKS, limit=1000)[0]}
    assert stored == ids


@pytest.mark.parametrize("mode", MODES)
def test_each_mode_finds_the_relevant_chunk(kb, mode):
    with kb.db.session() as session:
        hits = kb.searcher.search(
            session, "PgBouncer connection pooling", kb.scope(session, "sam"), k=3, mode=mode
        )
        assert hits and hits[0].document == "Infra Manual"
        assert "PgBouncer" in hits[0].text
        assert hits[0].page_start == 1


def test_rerank_mode_calls_the_reranker(kb):
    with kb.db.session() as session:
        kb.searcher.search(session, "travel policy", kb.scope(session, "guest"), mode="rerank")
        kb.searcher.search(session, "travel policy", kb.scope(session, "guest"), mode="hybrid")
    assert kb.encoders.reranked == ["travel policy"]


QUERIES = ["revenue net income", "PgBouncer pooling", "travel policy", "share repurchases"]


@pytest.mark.parametrize("mode", MODES)
def test_no_user_sees_another_departments_documents(kb, mode):
    allowed = {
        "fiona": {"Finance Report", "Public Statements", "Travel Policy"},
        "sam": {"Infra Manual", "Public Statements", "Travel Policy"},
        "guest": {"Public Statements", "Travel Policy"},
        "admin": {"Finance Report", "Infra Manual", "Public Statements", "Travel Policy"},
    }
    with kb.db.session() as session:
        for user, documents in allowed.items():
            seen = set()
            for query in QUERIES:
                hits = kb.searcher.search(session, query, kb.scope(session, user), k=50, mode=mode)
                seen |= {h.document for h in hits}
            assert seen <= documents, user
            if user == "admin":
                assert seen == documents


def test_stale_index_entries_cannot_leak(kb):
    """Moving a document to another department in SQL takes effect before any re-index."""
    with kb.db.session() as session:
        finance = session.scalar(select(Department.id).where(Department.name == "finance"))
        session.execute(
            update(Document)
            .where(Document.name == "Public Statements")
            .values(department_id=finance)
        )
        session.commit()
        for mode in MODES:
            hits = kb.searcher.search(
                session, "total revenue product", kb.scope(session, "guest"), k=50, mode=mode
            )
            assert all(h.document == "Travel Policy" for h in hits)


def test_old_versions_are_searched_only_on_request(kb):
    with kb.db.session() as session:
        current = kb.searcher.search(
            session, "travel policy flights", kb.scope(session, "guest"), k=10
        )
        assert [h.version for h in current if h.document == "Travel Policy"] == [2]
        history = kb.searcher.search(
            session, "travel policy flights", kb.scope(session, "guest", history=True), k=10
        )
        assert sorted(h.version for h in history if h.document == "Travel Policy") == [1, 2]


def test_table_search_returns_layout_for_sql(kb):
    with kb.db.session() as session:
        tables = kb.searcher.search_tables(
            session, "revenue net income", kb.scope(session, "fiona"), k=3
        )
        finance = [t for t in tables if t.document == "Finance Report"]
        assert finance and finance[0].columns == ["2025", "2024"]
        assert finance[0].row_labels == ["Revenue", "Net income"]
        assert kb.searcher.search_tables(session, "revenue", kb.scope(session, "sam"), k=5)
        assert all(
            t.document != "Finance Report"
            for t in kb.searcher.search_tables(session, "revenue", kb.scope(session, "sam"))
        )


def test_table_sql_answers_within_scope(kb):
    sql = TableSQL(str(kb.db_path))
    query = (
        "SELECT document, value_num FROM cells WHERE row_label = 'Revenue' "
        "AND column_label = '2025'"
    )
    with kb.db.session() as session:
        fiona, sam = kb.scope(session, "fiona"), kb.scope(session, "sam")
    assert sql.run(query, fiona).rows == [("Finance Report", 281724.0)]
    assert sql.run(query, sam).rows == []
    total = sql.run(
        "SELECT value_num FROM cells WHERE row_label LIKE '%Total revenue' "
        "AND column_label = '2024'",
        sam,
    )
    assert total.rows == [(245122.0,)]


@pytest.mark.parametrize(
    "statement",
    [
        "SELECT * FROM table_cells",
        "SELECT * FROM main.table_cells",
        "SELECT name FROM sqlite_master",
        "SELECT * FROM users",
        "PRAGMA table_info(cells)",
        "ATTACH DATABASE 'x.sqlite' AS x",
        "INSERT INTO table_cells (table_id) VALUES (1)",
        "DELETE FROM cells",
        "DROP VIEW cells",
        "SELECT 1; SELECT 2",
        "SELECT load_extension('evil')",
        "SELECT * FROM cells WHERE value_text IN (SELECT name FROM users)",
    ],
)
def test_table_sql_refuses_anything_but_reading_cells(kb, statement):
    with kb.db.session() as session:
        scope = kb.scope(session, "admin")
    with pytest.raises(SQLRefused):
        TableSQL(str(kb.db_path)).run(statement, scope)


def test_table_sql_limits_rows_and_time(kb):
    with kb.db.session() as session:
        scope = kb.scope(session, "admin")
    result = TableSQL(str(kb.db_path), max_rows=2).run("SELECT * FROM cells", scope)
    assert len(result.rows) == 2 and result.truncated
    endless = (
        "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT count(*) FROM n"
    )
    with pytest.raises(SQLRefused, match="longer than"):
        TableSQL(str(kb.db_path), timeout_s=0.2).run(endless, scope)
    grouped = TableSQL(str(kb.db_path)).run(
        "WITH r AS (SELECT document, value_num FROM cells) "
        "SELECT document, count(*) FROM r GROUP BY document ORDER BY document",
        scope,
    )
    assert [row[0] for row in grouped.rows] == ["Finance Report", "Public Statements"]


def test_image_search_finds_captioned_figures_in_scope(kb):
    kb.llm._replies += [
        ImageDescription(informative=False, kind="photo", caption="A logo."),  # report.docx
        ImageDescription(
            informative=True,
            kind="diagram",
            caption="Coolant flows from the pump to two heat exchangers.",
        ),
    ]
    kb.worker.run_until_idle()  # captions, then indexes the new image chunk and vector
    assert point_count(kb, IMAGES) == 1
    with kb.db.session() as session:
        hits = kb.searcher.search_images(session, "coolant pump diagram", kb.scope(session, "sam"))
        assert [h.document for h in hits] == ["Infra Manual"]
        assert hits[0].page == 2 and hits[0].chunk_id is not None
        assert (
            kb.searcher.search_images(session, "coolant pump diagram", kb.scope(session, "fiona"))
            == []
        )
