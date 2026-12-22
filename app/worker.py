"""Background worker: claims jobs from the database and runs them with bounded retries.

Run from the project root: uv run python -m app.worker
"""

import logging
import time
from collections.abc import Callable
from datetime import timedelta

from qdrant_client import QdrantClient
from sqlalchemy import DateTime, bindparam, text, update

from app.config import get_settings
from app.db.database import Database
from app.db.models import DocumentVersion, Job, utcnow
from app.ingestion.office import BadDocument
from app.ingestion.pipeline import RetryLater, caption_version, parse_version
from app.llm.provider import LLMProvider
from app.retrieval.encoders import Encoders
from app.retrieval.index import sync_version
from app.storage.blobs import BlobStore, LocalBlobStore

log = logging.getLogger("worker")
STALE_AFTER = timedelta(minutes=30)


class Worker:
    def __init__(
        self,
        db: Database,
        blobs: BlobStore,
        llm_factory: Callable[[], LLMProvider],
        index_factory: Callable[[], tuple[QdrantClient, Encoders]] | None = None,
    ):
        self.db = db
        self.blobs = blobs
        self._llm_factory = llm_factory
        self._llm: LLMProvider | None = None
        self._index_factory = index_factory
        self._index: tuple[QdrantClient, Encoders] | None = None
        # A worker only takes jobs it can run; without an index it leaves index jobs queued.
        self.kinds: tuple[str, ...] = ("parse", "caption") + (("index",) if index_factory else ())

    @property
    def llm(self) -> LLMProvider:
        if self._llm is None:
            self._llm = self._llm_factory()
        return self._llm

    @property
    def index(self) -> tuple[QdrantClient, Encoders]:
        if self._index is None:
            self._index = self._index_factory()
        return self._index

    def recover_stale(self) -> None:
        """Requeue jobs left running by a worker that crashed."""
        with self.db.session() as session:
            session.execute(
                update(Job)
                .where(Job.status == "running", Job.started_at < utcnow() - STALE_AFTER)
                .values(status="queued")
            )
            session.commit()

    def claim(self, kinds: tuple[str, ...] | None = None) -> int | None:
        with self.db.session() as session:
            # One statement, so two workers can never claim the same job.
            statement = text(
                "UPDATE jobs SET status = 'running', attempts = attempts + 1, started_at = :now "
                "WHERE id = (SELECT id FROM jobs WHERE status = 'queued' AND run_after <= :now "
                "AND kind IN :kinds ORDER BY id LIMIT 1) AND status = 'queued' RETURNING id"
            ).bindparams(bindparam("now", type_=DateTime), bindparam("kinds", expanding=True))
            kinds = list(kinds or self.kinds)
            row = session.execute(statement, {"now": utcnow(), "kinds": kinds}).first()
            session.commit()
            return row[0] if row else None

    def run_once(self, kinds: tuple[str, ...] | None = None) -> bool:
        job_id = self.claim(kinds)
        if job_id is None:
            return False
        with self.db.session() as session:
            job = session.get(Job, job_id)
            try:
                if job.kind == "parse":
                    parse_version(session, self.blobs, job.version_id)
                elif job.kind == "caption":
                    caption_version(session, self.blobs, self.llm, job.version_id)
                elif job.kind == "index":
                    client, encoders = self.index
                    result = sync_version(session, client, encoders, self.blobs, job.version_id)
                    log.info("job %s index: %s", job_id, result)
                else:
                    raise ValueError(f"unknown job kind {job.kind}")
            except Exception as exc:
                session.rollback()
                self._fail(session, job_id, exc)
            else:
                job.status, job.finished_at, job.error = "done", utcnow(), None
                session.commit()
                log.info("job %s %s done (version %s)", job_id, job.kind, job.version_id)
        return True

    def _fail(self, session, job_id: int, exc: Exception) -> None:
        job = session.get(Job, job_id)
        job.error = f"{type(exc).__name__}: {exc}"[:2000]
        permanent = isinstance(exc, BadDocument)  # a damaged file fails the same way every time
        if job.attempts < job.max_attempts and not permanent:
            delay = exc.delay_s if isinstance(exc, RetryLater) else 30 * 2 ** (job.attempts - 1)
            job.status, job.run_after = "queued", utcnow() + timedelta(seconds=delay)
            log.warning("job %s %s retry in %ss: %s", job_id, job.kind, delay, job.error)
        else:
            job.status, job.finished_at = "failed", utcnow()
            if job.kind == "parse":  # captions failing never fail the document itself
                version = session.get(DocumentVersion, job.version_id)
                version.status, version.error = "failed", job.error
            log.error("job %s %s failed: %s", job_id, job.kind, job.error)
        session.commit()

    def run_until_idle(self, kinds: tuple[str, ...] | None = None) -> None:
        """Run every job that is due now; leaves jobs scheduled for later in the queue."""
        while self.run_once(kinds):
            pass

    def run_forever(self, poll_s: float = 2.0) -> None:
        self.recover_stale()
        while True:
            if not self.run_once():
                time.sleep(poll_s)


def build_worker() -> Worker:
    from app.llm.provider import CloudLLM
    from app.llm.store import LLMStore
    from app.retrieval import qdrant_server
    from app.retrieval.encoders import LocalEncoders

    settings = get_settings()
    return Worker(
        Database(settings.database_url),
        LocalBlobStore(settings.blob_dir),
        lambda: CloudLLM(settings, LLMStore(settings.data_dir / "llm.sqlite")),
        lambda: (
            qdrant_server.connect(settings),
            LocalEncoders(settings.model_dir, settings.model_threads),
        ),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    build_worker().run_forever()
