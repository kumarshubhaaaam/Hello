import io
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bot.detector import NSFWDetector  # noqa: E402
from onnx_fixture import build_model  # noqa: E402

# Synthetic, entirely harmless colours. With the fixture model:
#   SAFE_RGB  -> p ~ 0.00   BLUR_RGB -> p ~ 0.60   BLOCK_RGB -> p ~ 0.96
SAFE_RGB = (60, 120, 200)
BLUR_RGB = (180, 150, 120)
BLOCK_RGB = (230, 140, 100)


@pytest.fixture(scope="session")
def model_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("model") / "fixture_nhwc.onnx"
    path.write_bytes(build_model("NHWC"))
    return path


@pytest.fixture(scope="session")
def detector(model_path):
    return NSFWDetector(model_path)


def make_png(rgb, size=(320, 240), mode="RGB") -> bytes:
    buf = io.BytesIO()
    Image.new(mode, size, rgb).save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture
def write_img(tmp_path):
    counter = {"n": 0}

    def _write(data: bytes) -> Path:
        counter["n"] += 1
        p = tmp_path / f"img{counter['n']}.bin"
        p.write_bytes(data)
        return p

    return _write
