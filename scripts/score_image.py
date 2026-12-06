#!/usr/bin/env python3
"""Print the NSFW score and the verdict for local image files.

Handy for calibrating sensitivity on your own safe samples.
Usage: python scripts/score_image.py [--model PATH] FILE [FILE ...]
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bot.config import SENSITIVITY_LEVELS  # noqa: E402
from bot.detector import NSFWDetector  # noqa: E402
from bot.pipeline import Limits, Thresholds, moderate_file  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+")
    parser.add_argument("--model", default=str(ROOT / "models" / "open_nsfw.onnx"))
    args = parser.parse_args()

    detector = NSFWDetector(args.model)
    limits = Limits(max_pixels=20_000_000, max_frames=5)
    for name in args.files:
        row = []
        for level, (blur_at, block_at) in SENSITIVITY_LEVELS.items():
            d = moderate_file(Path(name), detector, Thresholds(blur_at, block_at), limits)
            row.append(f"{level}={d.outcome.value}")
            score = d.score
        shown = "n/a" if score is None else f"{score:.4f}"
        print(f"{name}: score={shown}  " + "  ".join(row))
    return 0


if __name__ == "__main__":
    sys.exit(main())
