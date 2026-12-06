"""Automatic OpenNSFW ONNX model setup.

The model is taken from the ``opennsfw-standalone`` wheel on PyPI (MIT code,
Yahoo's BSD-2-Clause weights converted to ONNX). The wheel is pinned by
SHA-256, so a tampered download is rejected by pip.
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from .detector import DetectorError, NSFWDetector

log = logging.getLogger(__name__)

WHEEL_REQUIREMENT = (
    "opennsfw-standalone==0.0.6 "
    "--hash=sha256:e3357078a9f18c40d5c254f1396f47dcd46a2fbc819138b81f72087e17bec259\n"
)


class ModelSetupError(RuntimeError):
    pass


def validate_model(path: Path) -> float:
    """Load the model and run one inference. Returns the neutral-image score."""
    try:
        return NSFWDetector(path).self_test()
    except DetectorError as exc:
        raise ModelSetupError(str(exc)) from exc


def extract_model_from_wheel(wheel: Path, dest: Path) -> Path:
    """Copy the largest .onnx file inside ``wheel`` to ``dest`` after validating it."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    try:
        with zipfile.ZipFile(wheel) as zf:
            candidates = [i for i in zf.infolist() if i.filename.lower().endswith(".onnx")]
            if not candidates:
                raise ModelSetupError("no .onnx file found in the downloaded package")
            member = max(candidates, key=lambda i: i.file_size)
            with zf.open(member) as src, open(part, "wb") as out:
                shutil.copyfileobj(src, out)
        validate_model(part)
        os.replace(part, dest)
    finally:
        part.unlink(missing_ok=True)
    return dest


def download_wheel(target_dir: Path) -> Path:
    req = target_dir / "requirements.txt"
    req.write_text(WHEEL_REQUIREMENT)
    cmd = [
        sys.executable, "-m", "pip", "download",
        "--no-deps", "--only-binary=:all:", "--require-hashes",
        "--disable-pip-version-check", "-r", str(req), "-d", str(target_dir),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise ModelSetupError(
            "could not download the model package (is the network reachable?):\n"
            + proc.stderr.strip()[-800:]
        )
    wheels = list(target_dir.glob("*.whl"))
    if not wheels:
        raise ModelSetupError("download finished but no wheel was found")
    return wheels[0]


def ensure_model(dest: Path, force: bool = False) -> Path:
    """Make sure a valid model exists at ``dest``; download it if necessary."""
    dest = Path(dest)
    if dest.is_file() and not force:
        try:
            validate_model(dest)
            return dest
        except ModelSetupError:
            log.warning("existing model file is unusable; fetching it again")
    log.info("downloading the OpenNSFW ONNX model (one-time setup)...")
    with tempfile.TemporaryDirectory() as td:
        wheel = download_wheel(Path(td))
        extract_model_from_wheel(wheel, dest)
    log.info("model ready")
    return dest
