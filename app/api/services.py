"""What the API needs to answer requests, built once and shared by every request."""

from dataclasses import dataclass, field
from pathlib import Path

from app.agent.baseline import PlainRAG
from app.agent.graph import Agent
from app.api.ratelimit import RateLimiter
from app.db.database import Database
from app.ingestion.fetch import Fetcher
from app.llm.speech import Transcriber
from app.retrieval.search import Searcher
from app.storage.blobs import BlobStore
from app.worker import Worker

EVAL_DIR = Path("eval/results")
# action -> (requests, window in seconds). Free LLM quotas are the real limit on questions.
DEFAULT_LIMITS = {
    "query": (10, 60.0),
    "search": (60, 60.0),
    "upload": (20, 3600.0),
    "login": (10, 300.0),
    "transcribe": (20, 60.0),
}


@dataclass
class ApiServices:
    db: Database
    blobs: BlobStore
    searcher: Searcher
    agent: Agent
    baseline: PlainRAG
    worker: Worker | None = None
    limiter: RateLimiter = field(default_factory=lambda: RateLimiter(DEFAULT_LIMITS))
    eval_dir: Path = EVAL_DIR
    transcriber: Transcriber | None = None
    fetcher: Fetcher = field(default_factory=Fetcher)


def build_services() -> ApiServices:
    """Production wiring: one set of models shared by the API and its worker thread."""
    from app.agent.service import build
    from app.config import get_settings
    from app.storage.blobs import LocalBlobStore

    settings = get_settings()
    core = build(settings)
    blobs = LocalBlobStore(settings.blob_dir)
    searcher = core.searcher
    worker = Worker(core.db, blobs, lambda: core.llm, lambda: (searcher.client, searcher.encoders))
    return ApiServices(
        core.db,
        blobs,
        searcher,
        core.agent,
        core.baseline,
        worker,
        transcriber=Transcriber(settings),
    )
