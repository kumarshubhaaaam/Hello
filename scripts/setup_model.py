#!/usr/bin/env python3
"""Download and validate the OpenNSFW ONNX model.

Usage: python scripts/setup_model.py [--out models/open_nsfw.onnx] [--force]
"""
import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bot.model_setup import ModelSetupError, ensure_model  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(ROOT / "models" / "open_nsfw.onnx"))
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        path = ensure_model(Path(args.out), force=args.force)
    except ModelSetupError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"OK: model ready at {path} ({path.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
