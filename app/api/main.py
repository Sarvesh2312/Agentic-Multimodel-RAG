"""HTTP API: login, documents, search, questions (plain or streamed), conversations, feedback.

Run: uv run uvicorn app.api.main:app --port 8000

This module only assembles the app: the routes live in app/api/routes/, the shared
services in app/api/services.py and the per-request dependencies (session, logged-in user,
rate limits) in app/api/dependencies.py.
"""

import logging
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from qdrant_client.http.exceptions import ApiException

from app.api.routes import accounts, conversations, documents, questions
from app.api.services import ApiServices, build_services
from app.worker import Worker

log = logging.getLogger("api")
WORKER_POLL_S = 2.0
ROUTERS = (accounts.router, documents.router, questions.router, conversations.router)


def create_app(services: ApiServices, *, run_worker: bool = False) -> FastAPI:
    """The API over these services; run_worker also processes uploads in a thread."""
    stop = threading.Event()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        # Load the search models in the background, so the first question does not wait.
        threading.Thread(target=warm_up, args=(services,), name="warm-up", daemon=True).start()
        thread = None
        if run_worker and services.worker is not None:
            thread = threading.Thread(
                target=run_worker_loop, args=(services.worker, stop), name="worker", daemon=True
            )
            thread.start()
        yield
        stop.set()
        if thread:
            thread.join(timeout=10)

    app = FastAPI(title="Agentic RAG", version="0.5", lifespan=lifespan)
    app.state.services = services
    app.state.run_worker = run_worker
    app.add_exception_handler(ApiException, search_unavailable)
    for router in ROUTERS:
        app.include_router(router)
    return app


async def search_unavailable(_request, exc: ApiException) -> JSONResponse:
    log.error("search backend error: %s", exc)
    return JSONResponse(
        {"detail": "The search service is unavailable. Try again shortly."},
        status_code=503,
        headers={"Retry-After": "30"},
    )


def warm_up(services: ApiServices) -> None:
    try:
        services.searcher.encoders.warm_up()
    except Exception:  # a failure here only means the first question loads the models
        log.exception("model warm-up failed")


def run_worker_loop(worker: Worker, stop: threading.Event, poll_s: float = WORKER_POLL_S) -> None:
    worker.recover_stale()
    while not stop.is_set():
        try:
            busy = worker.run_once()
        except Exception:  # the worker records job failures; this guards the loop itself
            log.exception("worker loop error")
            busy = False
        if not busy:
            stop.wait(poll_s)


def _production_app() -> FastAPI:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return create_app(build_services(), run_worker=True)


def __getattr__(name: str):
    # `uvicorn app.api.main:app` builds the app on first access, so importing this module
    # (tests, tools) does not connect to Qdrant or load models.
    if name == "app":
        global app
        app = _production_app()
        return app
    raise AttributeError(name)


__all__ = ["ApiServices", "create_app"]
