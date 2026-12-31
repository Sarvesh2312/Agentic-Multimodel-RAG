"""SQLite-backed response cache and call log. The log also drives quota tracking."""

import sqlite3
import threading
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, target TEXT, text TEXT, created REAL);
CREATE TABLE IF NOT EXISTS calls (
    id INTEGER PRIMARY KEY, ts REAL, target TEXT, status TEXT,
    input_tokens INTEGER, output_tokens INTEGER, latency_s REAL
);
CREATE INDEX IF NOT EXISTS calls_target_ts ON calls (target, ts);
"""


class LLMStore:
    def __init__(self, path: Path | str, *, read_cache: bool = True):
        """read_cache=False sends every prompt to a model (replies are still saved and calls
        still logged), so a benchmark measures real latency."""
        self.read_cache = read_cache
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False, timeout=30)
        self._lock = threading.Lock()
        with self._lock, self._db:
            self._db.executescript(SCHEMA)

    def get_cached(self, key: str) -> tuple[str, str] | None:
        if not self.read_cache:
            return None
        with self._lock:
            return self._db.execute(
                "SELECT target, text FROM cache WHERE key = ?", (key,)
            ).fetchone()

    def put_cached(self, key: str, target: str, text: str) -> None:
        with self._lock, self._db:
            self._db.execute(
                "INSERT OR REPLACE INTO cache VALUES (?, ?, ?, ?)", (key, target, text, time.time())
            )

    def log_call(
        self, target: str, status: str, input_tokens: int, output_tokens: int, latency_s: float
    ) -> None:
        with self._lock, self._db:
            self._db.execute(
                "INSERT INTO calls (ts, target, status, input_tokens, output_tokens, latency_s) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (time.time(), target, status, input_tokens, output_tokens, latency_s),
            )

    def usage_since(
        self, target_prefix: str, since: float, *, answered_only: bool = False
    ) -> tuple[int, int, float | None]:
        """Return (calls, tokens, oldest timestamp) for targets starting with the prefix.

        answered_only counts just the calls the provider processed (it returned tokens), as
        daily quotas do; timeouts, server errors and rate-limit refusals are left out."""
        answered = " AND (status = 'ok' OR input_tokens > 0)" if answered_only else ""
        with self._lock:
            return self._db.execute(
                "SELECT COUNT(*), COALESCE(SUM(input_tokens + output_tokens), 0), MIN(ts) "
                f"FROM calls WHERE substr(target, 1, ?) = ? AND ts > ?{answered}",
                (len(target_prefix), target_prefix, since),
            ).fetchone()

    def close(self) -> None:
        self._db.close()
