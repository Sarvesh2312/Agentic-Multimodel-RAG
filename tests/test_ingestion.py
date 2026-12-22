import pytest
from sqlalchemy import func, select

from app.db.database import Database
from app.db.models import Chunk, DocumentVersion, ImageRecord, Job, TableCell
from app.ingestion.pipeline import ImageDescription
from app.ingestion.service import add_file
from app.llm.provider import FakeLLM, LLMError
from app.storage.blobs import LocalBlobStore
from app.worker import Worker


@pytest.fixture
def env(tmp_path):
    db = Database(f"sqlite:///{tmp_path / 'app.sqlite'}")
    blobs = LocalBlobStore(tmp_path / "blobs")
    llm = FakeLLM([])
    worker = Worker(db, blobs, lambda: llm)
    return db, blobs, worker, llm


def count(session, model, *where):
    return session.scalar(select(func.count()).select_from(model).where(*where))


def test_docx_is_parsed_into_chunks_tables_and_images(env, docx_bytes):
    db, blobs, worker, llm = env
    with db.session() as session:
        result = add_file(
            session, blobs, docx_bytes, "report.docx", department="finance", doc_date="2025"
        )
    assert result.created
    worker.run_until_idle(kinds=("parse",))
    with db.session() as session:
        version = session.get(DocumentVersion, result.version.id)
        assert version.status == "ready" and version.is_current
        chunk = session.scalars(select(Chunk).where(Chunk.kind == "text")).first()
        assert chunk.context == "report (2025) > OUR BUSINESS"
        revenue = session.scalar(
            select(TableCell).where(
                TableCell.row_label == "Revenue", TableCell.column_label == "2025"
            )
        )
        assert revenue.value_num == 281724
        assert count(session, ImageRecord, ImageRecord.status == "pending") == 1
        assert count(session, Job, Job.kind == "caption", Job.status == "queued") == 1


def test_unchanged_upload_is_skipped_and_new_content_becomes_new_version(
    env, docx_bytes, xlsx_bytes
):
    db, blobs, worker, _ = env
    with db.session() as session:
        first = add_file(session, blobs, docx_bytes, "a.docx", document_name="Manual")
    worker.run_until_idle(kinds=("parse",))
    with db.session() as session:
        again = add_file(session, blobs, docx_bytes, "a.docx", document_name="Manual")
        assert not again.created and again.version.id == first.version.id
        second = add_file(session, blobs, xlsx_bytes, "a.xlsx", document_name="Manual")
        assert second.created and second.version.number == 2
        # Re-adding the older file (e.g. re-running an import) does not create version 3.
        older = add_file(session, blobs, docx_bytes, "a.docx", document_name="Manual")
        assert not older.created and older.version.id == first.version.id
        # The old version stays current until the new one is parsed.
        assert session.get(DocumentVersion, first.version.id).is_current
    worker.run_until_idle(kinds=("parse",))
    with db.session() as session:
        assert not session.get(DocumentVersion, first.version.id).is_current
        assert session.get(DocumentVersion, second.version.id).is_current
        # Content of both versions is kept, for comparisons between versions.
        assert count(session, Chunk, Chunk.version_id == first.version.id) > 0


def test_reparse_does_not_duplicate_rows(env, docx_bytes):
    db, blobs, worker, _ = env
    with db.session() as session:
        version_id = add_file(session, blobs, docx_bytes, "r.docx").version.id
    worker.run_until_idle(kinds=("parse",))
    with db.session() as session:
        before = count(session, Chunk), count(session, TableCell), count(session, ImageRecord)
        session.add(Job(version_id=version_id, kind="parse"))
        session.commit()
    worker.run_until_idle(kinds=("parse",))
    with db.session() as session:
        assert (
            count(session, Chunk),
            count(session, TableCell),
            count(session, ImageRecord),
        ) == before


@pytest.mark.parametrize("name", ["broken.pdf", "broken.docx", "broken.xlsx"])
def test_damaged_file_fails_at_once_without_retries(env, name):
    db, blobs, worker, _ = env
    with db.session() as session:
        version_id = add_file(session, blobs, b"not a real file", name).version.id
    worker.run_once()
    with db.session() as session:
        job = session.scalars(select(Job)).one()
        assert job.status == "failed" and job.attempts == 1
        version = session.get(DocumentVersion, version_id)
        assert version.status == "failed" and "damaged" in version.error
        assert not version.is_current


def test_transient_parse_error_is_retried_then_marked_failed(env, monkeypatch):
    db, blobs, worker, _ = env
    import app.worker as worker_module

    def flaky(*_args):
        raise OSError("disk busy")

    monkeypatch.setattr(worker_module, "parse_version", flaky)
    with db.session() as session:
        version_id = add_file(session, blobs, b"%PDF-1.4", "a.pdf").version.id
        session.execute(Job.__table__.update().values(max_attempts=2))
        session.commit()
    worker.run_once()
    with db.session() as session:
        job = session.scalars(select(Job)).one()
        assert job.status == "queued" and job.attempts == 1
        job.run_after = job.created_at  # skip the back-off wait
        session.commit()
    worker.run_once()
    with db.session() as session:
        assert session.scalars(select(Job)).one().status == "failed"
        assert session.get(DocumentVersion, version_id).status == "failed"


def test_unsupported_and_empty_files_are_rejected(env):
    db, blobs, _, _ = env
    with db.session() as session:
        with pytest.raises(ValueError, match="unsupported"):
            add_file(session, blobs, b"x", "notes.txt")
        with pytest.raises(ValueError, match="empty"):
            add_file(session, blobs, b"", "a.pdf")


def test_captions_create_image_chunks_and_skip_decorative(env, pdf_bytes, docx_bytes):
    db, blobs, worker, llm = env
    with db.session() as session:
        add_file(session, blobs, pdf_bytes, "manual.pdf")
    worker.run_until_idle(kinds=("parse",))
    llm._replies.append(
        ImageDescription(
            informative=True,
            kind="diagram",
            caption="Coolant flows from the pump to two heat exchangers.",
            text_in_image="PUMP A",
        )
    )
    worker.run_until_idle()
    with db.session() as session:
        image = session.scalars(select(ImageRecord)).one()
        assert image.status == "captioned" and image.kind == "diagram"
        chunk = session.scalars(select(Chunk).where(Chunk.kind == "image")).one()
        assert chunk.image_id == image.id and chunk.page_start == 2
        assert chunk.text.startswith("Figure 1: Cooling loop overview\nCoolant flows")
        assert "PUMP A" in chunk.text
        assert chunk.section == ["2 Cooling System"]
        assert "Figure 1: Cooling loop overview" in llm.prompts[0]

    with db.session() as session:
        add_file(session, blobs, docx_bytes, "report.docx")
    worker.run_until_idle(kinds=("parse",))
    llm._replies.append(ImageDescription(informative=False, kind="photo", caption="A logo."))
    worker.run_until_idle()
    with db.session() as session:
        statuses = sorted(session.scalars(select(ImageRecord.status)).all())
        assert statuses == ["captioned", "decorative"]
        assert count(session, Chunk, Chunk.kind == "image") == 1


class QuotaExhausted:
    def structured(self, *args, **kwargs):
        raise LLMError("all quotas are used up for now")


def test_caption_quota_errors_postpone_job_without_failing_document(tmp_path, docx_bytes):
    db = Database(f"sqlite:///{tmp_path / 'app.sqlite'}")
    blobs = LocalBlobStore(tmp_path / "blobs")
    worker = Worker(db, blobs, QuotaExhausted)
    with db.session() as session:
        version_id = add_file(session, blobs, docx_bytes, "r.docx").version.id
    worker.run_until_idle()
    with db.session() as session:
        job = session.scalars(select(Job).where(Job.kind == "caption")).one()
        assert job.status == "queued" and job.attempts == 1 and "quota" in job.error
        assert job.run_after > job.created_at
        assert session.get(DocumentVersion, version_id).status == "ready"
