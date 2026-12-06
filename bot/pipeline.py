"""Synchronous moderation pipeline: decode -> score -> decide -> (blur)."""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from .detector import NSFWDetector
from .imaging import (
    CorruptImage,
    SuspiciousImage,
    UnsupportedImage,
    censored_placeholder,
    load_frames,
    variants,
    safe_transparency,
)

log = logging.getLogger(__name__)


class Outcome(str, Enum):
    SAFE = "safe"
    BLURRED = "blurred"
    BLOCKED = "blocked"        # explicit
    SUSPICIOUS = "suspicious"  # blocked: unsafe file
    ERROR = "error"            # blocked: could not verify (fail secure)
    UNSUPPORTED = "unsupported"
    CORRUPT = "corrupt"
    REJECTED = "rejected"      # too large / queue busy (handler level)


@dataclass(frozen=True)
class Limits:
    max_pixels: int
    max_frames: int


@dataclass(frozen=True)
class Thresholds:
    blur_at: float
    block_at: float

    def __post_init__(self) -> None:
        if not (0.0 < self.blur_at < self.block_at <= 1.0):
            raise ValueError("thresholds must satisfy 0 < blur_at < block_at <= 1")


@dataclass(frozen=True)
class Decision:
    outcome: Outcome
    score: float | None = None
    blurred: bytes | None = None
    safe_png: bytes | None = None


def moderate_file(
    path: Path, detector: NSFWDetector, thresholds: Thresholds, limits: Limits, transparency: int = 50
) -> Decision:
    """Never raises. Anything that is not clearly safe is not returned."""
    try:
        frames = load_frames(path, limits.max_pixels, limits.max_frames)
        score = max(detector.score(v) for f in frames for v in variants(f))
        if not math.isfinite(score) or not 0 <= score <= 1:
            return Decision(Outcome.ERROR)
        if score >= thresholds.block_at:
            return Decision(Outcome.BLOCKED, score)
        if score >= thresholds.blur_at:
            return Decision(Outcome.BLURRED, score, censored_placeholder())
        return Decision(Outcome.SAFE, score, safe_png=safe_transparency(frames[0], transparency))
    except UnsupportedImage:
        return Decision(Outcome.UNSUPPORTED)
    except CorruptImage:
        return Decision(Outcome.CORRUPT)
    except SuspiciousImage:
        return Decision(Outcome.SUSPICIOUS)
    except Exception as exc:  # noqa: BLE001 - fail secure on anything unexpected
        log.warning("moderation failed: %s", type(exc).__name__)
        return Decision(Outcome.ERROR)
