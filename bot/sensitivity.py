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

    async def load(self) -> None:
        stored = await self._db.get_setting(_KEY)
        if stored in SENSITIVITY_LEVELS:
            self._level = stored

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
