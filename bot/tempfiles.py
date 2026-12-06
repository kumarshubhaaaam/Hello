"""Private scratch space for downloaded originals, with guaranteed cleanup."""
from __future__ import annotations

import logging
import os
import time
import uuid
from pathlib import Path

log = logging.getLogger(__name__)

_ZEROS = b"\0" * 65536


def secure_delete(path: Path) -> None:
    """Overwrite a file with zeros (best effort) and unlink it."""
    try:
        remaining = path.stat().st_size
        with open(path, "r+b") as fh:
            while remaining > 0:
                step = min(remaining, len(_ZEROS))
                fh.write(_ZEROS[:step])
                remaining -= step
            fh.flush()
    except FileNotFoundError:
        return
    except OSError:
        pass  # still try to unlink below
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except OSError as exc:
        log.warning("could not delete temp file: %s", type(exc).__name__)


class TempStore:
    def __init__(self, root: Path, ttl: float) -> None:
        self.root = Path(root)
        self.ttl = ttl

    def prepare(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.root, 0o700)
        except OSError:
            pass
        removed = self.purge()
        if removed:
            log.info("removed %d leftover temp file(s) from a previous run", removed)

    def new_path(self) -> Path:
        return self.root / f"{uuid.uuid4().hex}.tmp"

    def purge(self) -> int:
        """Delete every file in the scratch directory."""
        return self._sweep(max_age=None)

    def cleanup_stale(self) -> int:
        """Delete files older than the TTL (crash leftovers)."""
        return self._sweep(max_age=self.ttl)

    def _sweep(self, max_age: float | None) -> int:
        removed = 0
        now = time.time()
        try:
            entries = list(os.scandir(self.root))
        except FileNotFoundError:
            return 0
        for entry in entries:
            try:
                if not entry.is_file(follow_symlinks=False):
                    continue
                if max_age is not None and now - entry.stat().st_mtime < max_age:
                    continue
            except OSError:
                continue
            secure_delete(Path(entry.path))
            removed += 1
        return removed
