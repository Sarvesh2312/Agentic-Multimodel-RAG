"""HTTP API: login, documents, search, questions (plain or streamed), conversations, feedback.

Run: uv run uvicorn app.api.main:app --port 8000
Every request acts as the logged-in user; what they may read is resolved from the
database for each call (Scope), never taken from the request.
"""

import json
import logging
import mimetypes
import threading
from collections.abc import Iterator
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from qdrant_client.http.exceptions import ApiException
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from app.agent.baseline import PlainRAG
from app.agent.graph import Agent, AgentResult
from app.api import auth
from app.api.ratelimit import RateLimiter
from app.api.schemas import (
    ConversationOut,
    DocumentOut,
    FeedbackRequest,
    LoginRequest,
    LoginResponse,
    MessageOut,
    NewUser,
    QueryRequest,
    QueryResponse,
    TranscriptOut,
    UploadResponse,
    UrlRequest,
    UserOut,
    VersionOut,
)
from app.db.database import Database
from app.db.models import (
    Conversation,
    Department,
    Document,
    DocumentVersion,
    Feedback,
    ImageRecord,
    Job,
    Message,
    User,
    WebSource,
)
from app.ingestion.fetch import Fetcher, FetchError, filename_for
from app.ingestion.service import _department_id, add_file
from app.ingestion.web import page_info
from app.llm.speech import MAX_AUDIO_BYTES, SpeechError, Transcriber, vocabulary_prompt
from app.retrieval.scope import Scope, access_tag
from app.retrieval.search import MODES, Searcher
from app.storage.blobs import BlobStore
from app.worker import Worker

log = logging.getLogger("api")
MAX_UPLOAD_BYTES = 50 * 1024 * 1024
HISTORY_TURNS = 3
EVAL_DIR = Path("eval/results")
DEFAULT_LIMITS = {
    "query": (10, 60.0),  # free LLM quotas are the real limit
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


def create_app(services: ApiServices, *, run_worker: bool = False) -> FastAPI:
    stop = threading.Event()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        thread = None
        if run_worker and services.worker is not None:
            thread = threading.Thread(
                target=_work, args=(services.worker, stop), name="worker", daemon=True
            )
            thread.start()
        yield
        stop.set()
        if thread:
            thread.join(timeout=10)

    app = FastAPI(title="Agentic RAG", version="0.5", lifespan=lifespan)

    @app.exception_handler(ApiException)
    async def search_unavailable(_request, exc: ApiException) -> JSONResponse:
        log.error("search backend error: %s", exc)
        return JSONResponse(
            {"detail": "The search service is unavailable. Try again shortly."},
            status_code=503,
            headers={"Retry-After": "30"},
        )

    bearer = HTTPBearer(auto_error=False)

    # Dependencies ------------------------------------------------------------------------

    def db_session() -> Iterator[Session]:
        with services.db.session() as session:
            yield session

    SessionDep = Annotated[Session, Depends(db_session)]

    def current_user(
        session: SessionDep,
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    ) -> User:
        user = auth.user_for_token(session, credentials.credentials) if credentials else None
        if user is None:
            raise HTTPException(401, "Log in first.", headers={"WWW-Authenticate": "Bearer"})
        return user

    UserDep = Annotated[User, Depends(current_user)]

    def admin_user(user: UserDep) -> User:
        if not user.is_admin:
            raise HTTPException(403, "Only admins may do this.")
        return user

    def limit(action: str, key: object) -> None:
        wait = services.limiter.check(action, key)
        if wait is not None:
            raise HTTPException(
                429,
                f"Too many {action} requests. Try again in {wait:.0f} s.",
                headers={"Retry-After": str(max(1, round(wait)))},
            )

    # Accounts ----------------------------------------------------------------------------

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "worker": run_worker and services.worker is not None}

    @app.post("/auth/login", response_model=LoginResponse)
    def login(body: LoginRequest, session: SessionDep) -> LoginResponse:
        limit("login", f"name:{body.name}")  # guessing one account's password is slow
        token = auth.login(session, body.name, body.password)
        if token is None:
            raise HTTPException(401, "Wrong name or password.")
        user = auth.user_for_token(session, token)
        return LoginResponse(token=token, user=user_out(session, user))

    @app.post("/auth/logout", status_code=204)
    def logout(
        session: SessionDep,
        credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    ) -> None:
        if credentials:
            auth.logout(session, credentials.credentials)

    @app.get("/me", response_model=UserOut)
    def me(user: UserDep, session: SessionDep) -> UserOut:
        return user_out(session, user)

    @app.get("/users", response_model=list[UserOut])
    def users(_admin: Annotated[User, Depends(admin_user)], session: SessionDep):
        return [user_out(session, u) for u in session.scalars(select(User).order_by(User.name))]

    @app.post("/users", response_model=UserOut, status_code=201)
    def create_user(
        body: NewUser, _admin: Annotated[User, Depends(admin_user)], session: SessionDep
    ) -> UserOut:
        if session.scalar(select(User).where(User.name == body.name)):
            raise HTTPException(409, f"User {body.name!r} exists.")
        user = User(
            name=body.name,
            department_id=_department_id(session, body.department),
            is_admin=body.is_admin,
        )
        session.add(user)
        session.flush()
        auth.set_password(session, user, body.password)
        return user_out(session, user)

    # Documents ---------------------------------------------------------------------------

    @app.get("/documents", response_model=list[DocumentOut])
    def documents(user: UserDep, session: SessionDep) -> list[DocumentOut]:
        query = select(Document).order_by(Document.name)
        if not user.is_admin:
            query = query.where(
                or_(Document.department_id.is_(None), Document.department_id == user.department_id)
            )
        return [document_out(session, d) for d in session.scalars(query)]

    @app.post("/transcribe", response_model=TranscriptOut)
    def transcribe(
        user: UserDep, session: SessionDep, audio: Annotated[UploadFile, File()]
    ) -> TranscriptOut:
        """Turn a spoken question into text. The audio is sent to the speech model and not
        stored. Whisper is told the names of the documents this user may read."""
        limit("transcribe", user.id)
        if services.transcriber is None:
            raise HTTPException(503, "Speech recognition is not configured.")
        data = audio.file.read(MAX_AUDIO_BYTES + 1)
        query = select(Document.name).order_by(Document.name)
        if not user.is_admin:
            query = query.where(
                or_(Document.department_id.is_(None), Document.department_id == user.department_id)
            )
        prompt = vocabulary_prompt(list(session.scalars(query)))
        try:
            result = services.transcriber.transcribe(
                data, filename=Path(audio.filename or "question.wav").name, prompt=prompt
            )
        except SpeechError as exc:
            raise HTTPException(400, f"Could not transcribe: {exc}.") from exc
        return TranscriptOut(text=result.text, model=result.model, seconds=result.seconds)

    @app.get("/versions/{version_id}", response_model=VersionOut)
    def version(version_id: int, user: UserDep, session: SessionDep) -> VersionOut:
        v = session.get(DocumentVersion, version_id)
        if v is None or not can_read(user, v.document):
            raise HTTPException(404, "No such version.")
        return version_out(session, v)

    @app.post("/documents", response_model=UploadResponse, status_code=201)
    def upload(
        user: UserDep,
        session: SessionDep,
        file: Annotated[UploadFile, File()],
        document_name: Annotated[str | None, Form()] = None,
        department: Annotated[str | None, Form()] = None,
        doc_date: Annotated[str | None, Form(pattern=r"^\d{4}(-\d{2}(-\d{2})?)?$")] = None,
    ) -> UploadResponse:
        limit("upload", user.id)
        filename = Path(file.filename or "upload").name
        name = (document_name or Path(filename).stem).strip()
        department = upload_target(session, user, name, department or None)
        data = file.file.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"Files may be at most {MAX_UPLOAD_BYTES // 2**20} MB.")
        return store(session, user, data, filename, name, department, doc_date)

    @app.post("/documents/url", response_model=UploadResponse, status_code=201)
    def add_url(body: UrlRequest, user: UserDep, session: SessionDep) -> UploadResponse:
        """Fetch a web page (or a linked PDF, Word or Excel file) and add it as a document.
        Adding the same URL again stores a new version only when the content changed."""
        limit("upload", user.id)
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
        return store(
            session, user, fetched.data, filename, name, department, doc_date,
            source=(body.url.strip(), fetched.url),
        )  # fmt: skip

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
                raise HTTPException(
                    400, f"{name!r} belongs to {current or 'everyone'}; upload it there."
                )
        return department

    def store(session, user, data, filename, name, department, doc_date, source=None):
        try:
            result = add_file(
                session,
                services.blobs,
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

    @app.get("/images/{image_id}")
    def image(image_id: int, user: UserDep, session: SessionDep) -> Response:
        record = session.get(ImageRecord, image_id)
        version = session.get(DocumentVersion, record.version_id) if record else None
        scope = Scope.for_user(session, user, history=True)
        if version is None or not scope.allows(
            version.id, access_tag(version.document.department_id)
        ):
            raise HTTPException(404, "No such image.")
        media = mimetypes.guess_type(record.blob_key)[0] or "application/octet-stream"
        return Response(services.blobs.get(record.blob_key), media_type=media)

    # Search and questions ----------------------------------------------------------------

    @app.get("/search")
    def search(
        user: UserDep,
        session: SessionDep,
        q: Annotated[str, Query(min_length=2, max_length=500)],
        mode: str = "hybrid",
        k: Annotated[int, Query(ge=1, le=50)] = 10,
        history: bool = False,
    ) -> list[dict[str, Any]]:
        if mode not in MODES:
            raise HTTPException(400, f"mode must be one of {list(MODES)}")
        limit("search", user.id)
        scope = Scope.for_user(session, user, history=history)
        return [asdict(h) for h in services.searcher.search(session, q, scope, k=k, mode=mode)]

    @app.post("/query", response_model=QueryResponse)
    def query(body: QueryRequest, user: UserDep, session: SessionDep) -> QueryResponse:
        limit("query", user.id)
        conversation, history = open_conversation(session, user, body)
        runner = services.agent if body.mode == "agent" else services.baseline
        result = (
            runner.run(body.question, user.id, history, outside=body.outside)
            if body.mode == "agent"
            else runner.run(body.question, user.id)
        )
        message = save_message(session, conversation, body, result)
        return QueryResponse(
            message_id=message.id, conversation_id=conversation.id, result=message.result
        )

    @app.post("/query/stream")
    def query_stream(body: QueryRequest, user: UserDep, session: SessionDep):
        """Server-sent events: one "step" per finished agent step, then "result"."""
        limit("query", user.id)
        conversation, history = open_conversation(session, user, body)
        conversation_id, user_id = conversation.id, user.id

        def events() -> Iterator[str]:
            try:
                if body.mode == "agent":
                    stream = services.agent.stream(
                        body.question, user_id, history, outside=body.outside
                    )
                else:
                    result = services.baseline.run(body.question, user_id)
                    stream = iter([{"type": "result", "result": result}])
                for event in stream:
                    if event["type"] == "step":
                        yield sse("step", event["step"])
                        continue
                    with services.db.session() as s:
                        convo = s.get(Conversation, conversation_id)
                        message = save_message(s, convo, body, event["result"])
                        payload = {
                            "message_id": message.id,
                            "conversation_id": conversation_id,
                            "result": message.result,
                        }
                    yield sse("result", payload)
            except ApiException:
                log.exception("search backend error")
                yield sse("error", {"detail": "The search service is unavailable. Try again."})
            except Exception:  # report to the client instead of cutting the stream
                log.exception("query failed")
                yield sse("error", {"detail": "The question could not be answered (server error)."})

        return StreamingResponse(events(), media_type="text/event-stream")

    # Conversations and feedback ----------------------------------------------------------

    @app.get("/conversations", response_model=list[ConversationOut])
    def conversations(user: UserDep, session: SessionDep) -> list[ConversationOut]:
        rows = session.scalars(
            select(Conversation)
            .where(Conversation.user_id == user.id)
            .order_by(Conversation.id.desc())
        )
        return [ConversationOut(id=c.id, title=c.title, created_at=c.created_at) for c in rows]

    @app.get("/conversations/{conversation_id}", response_model=ConversationOut)
    def conversation(conversation_id: int, user: UserDep, session: SessionDep):
        c = owned_conversation(session, user, conversation_id)
        return ConversationOut(
            id=c.id,
            title=c.title,
            created_at=c.created_at,
            messages=[message_out(session, m, user, full=False) for m in c.messages],
        )

    @app.get("/messages/{message_id}", response_model=MessageOut)
    def message(message_id: int, user: UserDep, session: SessionDep) -> MessageOut:
        return message_out(session, owned_message(session, user, message_id), user, full=True)

    @app.post("/messages/{message_id}/feedback", status_code=204)
    def feedback(
        message_id: int, body: FeedbackRequest, user: UserDep, session: SessionDep
    ) -> None:
        message = owned_message(session, user, message_id)
        if body.rating < 0:
            # A poor answer must not be handed out again from the answer cache.
            services.agent.forget_answer((message.result or {}).get("cache_key", ""))
        record = session.scalar(
            select(Feedback).where(Feedback.message_id == message_id, Feedback.user_id == user.id)
        )
        if record is None:
            session.add(
                Feedback(
                    message_id=message_id, user_id=user.id, rating=body.rating, comment=body.comment
                )
            )
        else:
            record.rating, record.comment = body.rating, body.comment
        session.commit()

    @app.get("/evaluation")
    def evaluation(user: UserDep, session: SessionDep) -> dict[str, Any]:
        reports = {}
        for name in ("retrieval", "e2e"):
            path = services.eval_dir / f"{name}.json"
            if path.exists():
                reports[name] = json.loads(path.read_text(encoding="utf-8"))
        ratings = dict(
            session.execute(select(Feedback.rating, func.count()).group_by(Feedback.rating)).all()
        )
        reports["feedback"] = {"up": ratings.get(1, 0), "down": ratings.get(-1, 0)}
        return reports

    # Helpers that need the services ------------------------------------------------------

    def open_conversation(
        session: Session, user: User, body: QueryRequest
    ) -> tuple[Conversation, list[tuple[str, str]]]:
        if body.conversation_id is None:
            conversation = Conversation(user_id=user.id, title=body.question[:200])
            session.add(conversation)
            session.commit()
            return conversation, []
        conversation = owned_conversation(session, user, body.conversation_id)
        turns = [(m.standalone_question, m.answer) for m in conversation.messages]
        return conversation, turns[-HISTORY_TURNS:]

    return app


# Plain helpers -----------------------------------------------------------------------------


def _work(worker: Worker, stop: threading.Event, poll_s: float = 2.0) -> None:
    worker.recover_stale()
    while not stop.is_set():
        try:
            busy = worker.run_once()
        except Exception:  # the worker records job failures; this guards the loop itself
            log.exception("worker loop error")
            busy = False
        if not busy:
            stop.wait(poll_s)


def sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


def can_read(user: User, document: Document) -> bool:
    return (
        user.is_admin
        or document.department_id is None
        or document.department_id == user.department_id
    )


def user_out(session: Session, user: User) -> UserOut:
    department = session.get(Department, user.department_id) if user.department_id else None
    return UserOut(
        id=user.id,
        name=user.name,
        department=department.name if department else None,
        is_admin=user.is_admin,
    )


def version_out(session: Session, v: DocumentVersion) -> VersionOut:
    jobs = session.scalars(select(Job).where(Job.version_id == v.id).order_by(Job.id)).all()
    return VersionOut(
        id=v.id,
        number=v.number,
        filename=v.filename,
        size=v.size,
        doc_date=v.doc_date,
        status=v.status,
        error=v.error,
        is_current=v.is_current,
        warnings=v.warnings or [],
        created_at=v.created_at,
        source_url=source.final_url if (source := session.get(WebSource, v.id)) else None,
        jobs=[
            {"kind": j.kind, "status": j.status, "attempts": j.attempts, "error": j.error}
            for j in jobs
        ],
    )


def document_out(session: Session, d: Document) -> DocumentOut:
    return DocumentOut(
        id=d.id,
        name=d.name,
        department=d.department.name if d.department else None,
        versions=[version_out(session, v) for v in d.versions],
    )


def owned_conversation(session: Session, user: User, conversation_id: int) -> Conversation:
    c = session.get(Conversation, conversation_id)
    if c is None or c.user_id != user.id:
        raise HTTPException(404, "No such conversation.")
    return c


def owned_message(session: Session, user: User, message_id: int) -> Message:
    m = session.get(Message, message_id)
    if m is None or owned_conversation(session, user, m.conversation_id) is None:
        raise HTTPException(404, "No such message.")
    return m


def message_out(session: Session, m: Message, user: User, *, full: bool) -> MessageOut:
    rating = session.scalar(
        select(Feedback.rating).where(Feedback.message_id == m.id, Feedback.user_id == user.id)
    )
    return MessageOut(
        id=m.id,
        conversation_id=m.conversation_id,
        question=m.question,
        standalone_question=m.standalone_question,
        mode=m.mode,
        status=m.status,
        answer=m.answer,
        created_at=m.created_at,
        feedback=rating,
        result=m.result if full else None,
    )


def save_message(
    session: Session, conversation: Conversation, body: QueryRequest, result: AgentResult
) -> Message:
    data = json.loads(json.dumps(result.to_dict(), default=str))
    message = Message(
        conversation_id=conversation.id,
        question=body.question,
        standalone_question=result.question,
        mode=body.mode,
        status=result.status,
        answer=result.answer,
        result=data,
    )
    session.add(message)
    session.commit()
    return message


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
