"""Sliding-window rate limits per user and action, kept in memory (one API process)."""

import threading
import time
from collections import defaultdict, deque
from collections.abc import Hashable


class RateLimiter:
    def __init__(self, limits: dict[str, tuple[int, float]], clock=time.monotonic):
        """limits: action -> (max events, window in seconds)."""
        self.limits = limits
        self._clock = clock
        self._events: dict[tuple[str, Hashable], deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, action: str, key: Hashable) -> float | None:
        """Record the event and return None, or return seconds to wait if over the limit.
        key is a user id, or another value such as a login name."""
        count, window = self.limits[action]
        now = self._clock()
        with self._lock:
            events = self._events[(action, key)]
            while events and events[0] <= now - window:
                events.popleft()
            if len(events) >= count:
                return events[0] + window - now
            events.append(now)
            return None
