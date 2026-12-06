"""Anonymous statistics and persisted settings (SQLite, stdlib only).

Only aggregate counters are stored: no user ids, chat ids, file ids or images.
"""
from __future__ import annotations

import asyncio
import logging
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

log = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS daily_stats (
    day      TEXT    NOT NULL,
    outcome  TEXT    NOT NULL,
    count    INTEGER NOT NULL DEFAULT 0,
    total_ms INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (day, outcome)
);
CREATE TABLE IF NOT EXISTS settings (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""
RETENTION_DAYS = 400


def _today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


class Database:
    def __init__(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.executescript(_SCHEMA)
            cutoff = (datetime.now(timezone.utc) - timedelta(days=RETENTION_DAYS)).strftime("%Y-%m-%d")
            self._conn.execute("DELETE FROM daily_stats WHERE day < ?", (cutoff,))
            self._conn.commit()

    # --- synchronous primitives -------------------------------------------------
    def _record(self, outcome: str, ms: int) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO daily_stats(day, outcome, count, total_ms) VALUES(?, ?, 1, ?) "
                "ON CONFLICT(day, outcome) DO UPDATE SET "
                "count = count + 1, total_ms = total_ms + excluded.total_ms",
                (_today(), outcome, ms),
            )
            self._conn.commit()

    def _summary(self) -> dict:
        today = _today()
        week = (datetime.now(timezone.utc) - timedelta(days=6)).strftime("%Y-%m-%d")
        out: dict = {}
        with self._lock:
            for label, since in (("today", today), ("week", week), ("all", "0000-00-00")):
                rows = self._conn.execute(
                    "SELECT outcome, SUM(count), SUM(total_ms) FROM daily_stats "
                    "WHERE day >= ? GROUP BY outcome",
                    (since,),
                ).fetchall()
                out[label] = {r[0]: int(r[1]) for r in rows}
                total = sum(int(r[1]) for r in rows)
                ms = sum(int(r[2]) for r in rows)
                out[label + "_avg_ms"] = (ms / total) if total else 0.0
        return out

    def _get_setting(self, key: str) -> str | None:
        with self._lock:
            row = self._conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def _set_setting(self, key: str, value: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO settings(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )
            self._conn.commit()

    # --- async API -------------------------------------------------------------
    async def record(self, outcome: str, ms: int = 0) -> None:
        """Statistics must never break moderation, so errors are swallowed."""
        try:
            await asyncio.to_thread(self._record, outcome, int(ms))
        except Exception as exc:  # noqa: BLE001
            log.warning("could not record stats: %s", type(exc).__name__)

    async def summary(self) -> dict:
        return await asyncio.to_thread(self._summary)

    async def get_setting(self, key: str) -> str | None:
        return await asyncio.to_thread(self._get_setting, key)

    async def set_setting(self, key: str, value: str) -> None:
        await asyncio.to_thread(self._set_setting, key, value)

    def close(self) -> None:
        with self._lock:
            self._conn.close()
