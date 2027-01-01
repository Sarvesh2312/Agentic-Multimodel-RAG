"""Caches that save LLM calls and web searches, above the LLM reply cache in app/llm/store.py.

Three layers, cheapest first:

1. Answer cache (here): a verified answer is reused when the same question is asked again
   by anyone who can read exactly the same document versions. A hit costs no LLM call and
   no search.
2. Web search cache (here): the same web query within an hour reuses the results, which
   saves the Tavily free quota.
3. LLM reply cache (app/llm/store.py): an identical prompt is never sent twice.

Questions match only exactly, after normalising case, punctuation and spacing. Matching by
meaning (embedding similarity) was measured and rejected: questions that need different
answers ("revenue in 2024" against "in 2025", "CSF 2.0" against "CSF 1.1") score higher
(0.94 to 0.96) than real rewordings of one question (0.75 to 0.96), so any threshold would
serve wrong answers, and a verified-answer system must not.
"""

import hashlib
import json
import re
import sqlite3
import threading
import time
import unicodedata
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from app.agent import prompts
from app.retrieval.scope import Scope
from app.retrieval.web_search import WebResult

if TYPE_CHECKING:
    from app.agent.result import AgentResult
    from app.agent.run import Run

# Bump when a code change alters answers, so answers saved by older code are not reused.
CACHE_VERSION = 2

HOUR_S = 3_600
DAY_S = 86_400
# How long an answer stays valid, by where it came from. Document answers also end as soon
# as the user's readable document versions change, because those are part of the key.
ANSWER_TTL_S = {"documents": 30 * DAY_S, "general": 7 * DAY_S, "web": HOUR_S}
WEB_TTL_S = HOUR_S

SCHEMA = """
CREATE TABLE IF NOT EXISTS entries (
    namespace TEXT NOT NULL,
    key TEXT NOT NULL,
    value TEXT NOT NULL,
    created REAL NOT NULL,
    expires REAL NOT NULL,
    PRIMARY KEY (namespace, key)
);
CREATE INDEX IF NOT EXISTS entries_expires ON entries (expires);
"""

FILLER = re.compile(r"^(?:please|pls|kindly)\s+|\s+(?:please|pls)$")


def normalize_question(text: str) -> str:
    """Lower case, typographic quotes unified, punctuation and extra spaces removed.

    Keeps what changes meaning: digits, decimals ("2.0"), %, currency signs, apostrophes
    and hyphens."""
    text = unicodedata.normalize("NFKC", text).casefold()
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", text)  # sentence dots, not "2.0"
    text = re.sub(r"[^\w\s.%$€£₹'-]", " ", text)
    text = " ".join(text.split())
    return FILLER.sub("", text).strip()


def prompts_fingerprint() -> str:
    """Changes whenever any prompt text changes, so answers from old prompts are not reused."""
    texts = sorted(
        (name, value)
        for name, value in vars(prompts).items()
        if name.isupper() and isinstance(value, str)
    )
    return hashlib.sha256(json.dumps(texts).encode()).hexdigest()[:16]


def digest(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


class ResultCache:
    """A small key-value store with expiry, in SQLite, safe to share between threads."""

    def __init__(self, path: Path | str):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False, timeout=30)
        self._lock = threading.Lock()
        with self._lock, self._db:
            self._db.executescript(SCHEMA)

    def get(self, namespace: str, key: str) -> tuple[Any, float] | None:
        """(value, time saved), or None when missing or expired."""
        with self._lock:
            row = self._db.execute(
                "SELECT value, created FROM entries WHERE namespace = ? AND key = ? "
                "AND expires > ?",
                (namespace, key, time.time()),
            ).fetchone()
        return (json.loads(row[0]), row[1]) if row else None

    def put(self, namespace: str, key: str, value: Any, ttl_s: float) -> None:
        now = time.time()
        with self._lock, self._db:
            self._db.execute("DELETE FROM entries WHERE expires <= ?", (now,))
            self._db.execute(
                "INSERT OR REPLACE INTO entries VALUES (?, ?, ?, ?, ?)",
                (namespace, key, json.dumps(value, default=str), now, now + ttl_s),
            )

    def delete(self, namespace: str, key: str) -> bool:
        with self._lock, self._db:
            cursor = self._db.execute(
                "DELETE FROM entries WHERE namespace = ? AND key = ?", (namespace, key)
            )
        return cursor.rowcount > 0

    def clear(self, namespace: str | None = None) -> int:
        with self._lock, self._db:
            if namespace is None:
                cursor = self._db.execute("DELETE FROM entries")
            else:
                cursor = self._db.execute("DELETE FROM entries WHERE namespace = ?", (namespace,))
        return cursor.rowcount

    def stats(self) -> dict[str, int]:
        """Live entries per namespace."""
        with self._lock:
            rows = self._db.execute(
                "SELECT namespace, COUNT(*) FROM entries WHERE expires > ? GROUP BY namespace",
                (time.time(),),
            ).fetchall()
        return dict(rows)

    def close(self) -> None:
        self._db.close()


# Facades used by the agent -----------------------------------------------------------------

ANSWER = "answer"
WEB = "web"


class AnswerCache:
    """Saved verified answers, shared only between users who read the same documents."""

    def __init__(self, store: ResultCache, *, options: tuple = ()):
        self.store = store
        self.options = options  # agent settings that change answers, part of every key
        self.prompts = prompts_fingerprint()

    def key(self, run: "Run") -> str:
        """Same key only for the same question, asked with the same options, by users who can
        read exactly the same document versions (current and old), under the same prompts."""
        every = Scope.for_user(run.session, run.user, history=True)
        current = Scope.for_user(run.session, run.user)
        return digest(
            CACHE_VERSION,
            self.prompts,
            normalize_question(run.question),
            sorted(every.version_ids),
            sorted(current.version_ids),
            sorted(every.access) if every.access is not None else None,
            run.outside,
            *self.options,
        )

    def lookup(self, key: str) -> tuple[dict, float] | None:
        """(saved result, when it was saved), or None."""
        return self.store.get(ANSWER, key)

    def save(self, run: "Run", result: "AgentResult") -> bool:
        """Keep good answers only: refusals may be a model's mistake and deserve a fresh try,
        and an answer made while a model call failed may be weaker than usual."""
        ttl = ANSWER_TTL_S.get(result.source)
        failed = any(s.error for s in run.trace.steps) or any(c.error for c in run.trace.llm_calls)
        if not run.cache_key or ttl is None or failed:
            return False
        if result.status not in ("answered", "partial"):
            return False
        result.cache_key = run.cache_key
        data = json.loads(json.dumps(result.to_dict(), default=str))
        self.store.put(ANSWER, run.cache_key, data, ttl)
        return True

    def forget(self, key: str) -> bool:
        return bool(key) and self.store.delete(ANSWER, key)


class WebSearchCache:
    """A web search client whose results are reused for an hour (Proxy pattern)."""

    def __init__(self, client, store: ResultCache | None):
        self.client = client  # e.g. TavilySearch
        self.store = store  # None: every search goes to the web

    def search(self, query: str, detail: dict) -> list["WebResult"]:
        key = normalize_question(query)
        if self.store is not None and (hit := self.store.get(WEB, key)):
            detail["cached"] = True
            return [WebResult(**r) for r in hit[0]]
        results = self.client.search(query)
        if self.store is not None and results:
            self.store.put(WEB, key, [asdict(r) for r in results], WEB_TTL_S)
        return results
