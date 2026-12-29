"""Builds the agent and the baseline from settings: Qdrant server, local models, cloud LLMs."""

from dataclasses import dataclass

from sqlalchemy import select

from app.agent.baseline import PlainRAG
from app.agent.cache import ResultCache
from app.agent.graph import Agent, Limits
from app.config import Settings, get_settings
from app.db.database import Database
from app.db.models import User
from app.llm.provider import CloudLLM, LLMProvider
from app.llm.store import LLMStore
from app.retrieval import qdrant_server
from app.retrieval.encoders import LocalEncoders
from app.retrieval.search import Searcher
from app.retrieval.table_sql import TableSQL
from app.retrieval.web_search import TavilySearch


@dataclass
class Services:
    db: Database
    agent: Agent
    baseline: PlainRAG
    searcher: Searcher | None = None
    llm: LLMProvider | None = None

    def user_id(self, name: str) -> int:
        with self.db.session() as session:
            user_id = session.scalar(select(User.id).where(User.name == name))
        if user_id is None:
            raise SystemExit(f"Unknown user {name!r}.")
        return user_id


def sqlite_path(database_url: str) -> str:
    if not database_url.startswith("sqlite:///"):
        raise ValueError("table SQL needs the SQLite database")
    return database_url.removeprefix("sqlite:///")


def build(
    settings: Settings | None = None,
    llm: LLMProvider | None = None,
    limits: Limits | None = None,
    *,
    cache: bool = True,
) -> Services:
    """cache=False turns the answer and web search caches off, as the benchmarks need:
    they must measure the current code, not answers saved by an earlier version."""
    settings = settings or get_settings()
    db = Database(settings.database_url)
    searcher = Searcher(
        qdrant_server.connect(settings), LocalEncoders(settings.model_dir, settings.model_threads)
    )
    llm = llm or CloudLLM(settings, LLMStore(settings.data_dir / "llm.sqlite"))
    key = settings.tavily_api_key.get_secret_value()
    agent = Agent(
        db,
        searcher,
        TableSQL(sqlite_path(settings.database_url)),
        llm,
        limits,
        web=TavilySearch(key) if key else None,
        general_knowledge=settings.allow_general_knowledge,
        cache=ResultCache(settings.data_dir / "cache.sqlite")
        if cache and settings.answer_cache
        else None,
    )
    return Services(db, agent, PlainRAG(db, searcher, llm), searcher, llm)
