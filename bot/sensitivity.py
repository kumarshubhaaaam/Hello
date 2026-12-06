"""Moderation sensitivity, persisted in the settings table."""
from __future__ import annotations

import logging

from .config import SENSITIVITY_LEVELS
from .pipeline import Thresholds
from .stats import Database

log = logging.getLogger(__name__)
_KEY = "sensitivity"


class SensitivityStore:
    def __init__(self, db: Database, default: str) -> None:
        self._db = db
        self._level = default
        self._transparency = 50

    async def load(self) -> None:
        stored = await self._db.get_setting(_KEY)
        if stored in SENSITIVITY_LEVELS:
            self._level = stored
        stored_pct = await self._db.get_setting("transparency")
        if stored_pct and stored_pct.isdigit() and 10 <= int(stored_pct) <= 100:
            self._transparency = int(stored_pct)

    @property
    def transparency(self) -> int:
        return self._transparency

    async def set_transparency(self, percent: int) -> None:
        if not 10 <= percent <= 100:
            raise ValueError("transparency must be 10–100")
        await self._db.set_setting("transparency", str(percent))
        self._transparency = percent

    @property
    def level(self) -> str:
        return self._level

    @property
    def thresholds(self) -> Thresholds:
        blur_at, block_at = SENSITIVITY_LEVELS[self._level]
        return Thresholds(blur_at, block_at)

    async def set(self, level: str) -> None:
        if level not in SENSITIVITY_LEVELS:
            raise ValueError(f"unknown sensitivity: {level}")
        await self._db.set_setting(_KEY, level)
        self._level = level
