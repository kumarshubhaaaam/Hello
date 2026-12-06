"""Configuration, loaded exclusively from environment variables."""
from __future__ import annotations

import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

ROOT = Path(__file__).resolve().parent.parent

# level -> (blur_at, block_at): NSFW probability thresholds.
SENSITIVITY_LEVELS: dict[str, tuple[float, float]] = {
    "low": (0.50, 0.90),
    "medium": (0.30, 0.80),
    "high": (0.15, 0.65),
}

_TOKEN_RE = re.compile(r"^\d{5,}:[A-Za-z0-9_-]{20,}$")


class ConfigError(RuntimeError):
    """Raised when the environment is missing or has invalid settings."""


def _num(env: Mapping[str, str], name: str, default, cast, lo, hi):
    raw = env.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = cast(raw.strip())
    except ValueError:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from None
    if not (lo <= value <= hi):
        raise ConfigError(f"{name} must be between {lo} and {hi}, got {value}")
    return value


@dataclass(frozen=True)
class Config:
    bot_token: str
    owner_id: int
    model_path: Path
    db_path: Path
    temp_dir: Path
    heartbeat_path: Path
    default_sensitivity: str
    workers: int
    queue_size: int
    ort_threads: int
    job_timeout: float
    max_image_bytes: int
    max_pixels: int
    max_frames: int
    rate_items: int
    rate_window: float
    album_wait: float
    temp_ttl: float
    log_level: str

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Config":
        env = os.environ if env is None else env

        token = (env.get("BOT_TOKEN") or "").strip()
        if not token:
            raise ConfigError("BOT_TOKEN is required")
        if not _TOKEN_RE.match(token):
            raise ConfigError("BOT_TOKEN does not look like a valid Telegram bot token")

        owner_raw = (env.get("OWNER_ID") or "").strip()
        if not owner_raw:
            raise ConfigError("OWNER_ID is required (your numeric Telegram user id)")
        try:
            owner_id = int(owner_raw)
        except ValueError:
            raise ConfigError("OWNER_ID must be a numeric Telegram user id") from None
        if owner_id <= 0:
            raise ConfigError("OWNER_ID must be a positive integer")

        level = (env.get("DEFAULT_SENSITIVITY") or "medium").strip().lower()
        if level not in SENSITIVITY_LEVELS:
            raise ConfigError(
                f"DEFAULT_SENSITIVITY must be one of {', '.join(SENSITIVITY_LEVELS)}"
            )

        def path(name: str, default: Path) -> Path:
            raw = (env.get(name) or "").strip()
            return Path(raw) if raw else default

        max_mb = _num(env, "MAX_IMAGE_MB", 20.0, float, 0.1, 20.0)

        return cls(
            bot_token=token,
            owner_id=owner_id,
            model_path=path("MODEL_PATH", ROOT / "models" / "open_nsfw.onnx"),
            db_path=path("DB_PATH", ROOT / "data" / "stats.db"),
            temp_dir=path("TEMP_DIR", Path(tempfile.gettempdir()) / "modbot"),
            heartbeat_path=path("HEARTBEAT_PATH", Path(tempfile.gettempdir()) / "modbot-heartbeat"),
            default_sensitivity=level,
            workers=_num(env, "WORKERS", 2, int, 1, 16),
            queue_size=_num(env, "QUEUE_SIZE", 100, int, 1, 10_000),
            ort_threads=_num(env, "ORT_THREADS", 1, int, 1, 16),
            job_timeout=_num(env, "JOB_TIMEOUT", 60.0, float, 5.0, 600.0),
            max_image_bytes=int(max_mb * 1024 * 1024),
            max_pixels=_num(env, "MAX_PIXELS", 20_000_000, int, 100_000, 100_000_000),
            max_frames=_num(env, "MAX_FRAMES", 5, int, 1, 20),
            rate_items=_num(env, "RATE_LIMIT_ITEMS", 20, int, 1, 1000),
            rate_window=_num(env, "RATE_LIMIT_WINDOW", 60.0, float, 1.0, 3600.0),
            album_wait=_num(env, "ALBUM_WAIT", 0.8, float, 0.2, 5.0),
            temp_ttl=_num(env, "TEMP_TTL", 300.0, float, 30.0, 86400.0),
            log_level=(env.get("LOG_LEVEL") or "INFO").strip().upper(),
        )
