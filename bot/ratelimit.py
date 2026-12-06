"""Per-user sliding-window rate limiter with bounded memory."""
from __future__ import annotations

import time
from collections import deque
from typing import Callable


class RateLimiter:
    def __init__(
        self,
        max_items: int,
        window: float,
        exempt: set[int] | None = None,
        clock: Callable[[], float] = time.monotonic,
        notice_cooldown: float = 5.0,
    ) -> None:
        self.max_items = max_items
        self.window = window
        self.exempt = exempt or set()
        self._clock = clock
        self._events: dict[int, deque[float]] = {}
        self._last_notice: dict[int, float] = {}
        self._cooldown = notice_cooldown

    def _trim(self, dq: deque[float], now: float) -> None:
        while dq and now - dq[0] >= self.window:
            dq.popleft()

    def check(self, user_id: int, count: int = 1) -> tuple[bool, float]:
        """Try to consume ``count`` slots. Returns (allowed, retry_after_seconds)."""
        if user_id in self.exempt:
            return True, 0.0
        now = self._clock()
        dq = self._events.setdefault(user_id, deque())
        self._trim(dq, now)
        if count > self.max_items:
            return False, self.window
        if len(dq) + count > self.max_items:
            need = len(dq) + count - self.max_items
            retry = max(0.0, dq[need - 1] + self.window - now)
            return False, retry
        dq.extend([now] * count)
        return True, 0.0

    def should_notify(self, user_id: int) -> bool:
        """Throttle "slow down" replies so a flood does not trigger a reply flood."""
        now = self._clock()
        last = self._last_notice.get(user_id)
        if last is not None and now - last < self._cooldown:
            return False
        self._last_notice[user_id] = now
        return True

    def purge(self) -> None:
        """Drop idle users so memory stays bounded."""
        now = self._clock()
        for uid in list(self._events):
            dq = self._events[uid]
            self._trim(dq, now)
            if not dq:
                del self._events[uid]
        for uid in list(self._last_notice):
            if now - self._last_notice[uid] >= max(self._cooldown, self.window):
                del self._last_notice[uid]
