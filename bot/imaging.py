"""Safe image decoding and irreversible blurring (Pillow)."""
from __future__ import annotations

import io
import warnings
from pathlib import Path

from PIL import Image, ImageFilter, ImageOps

# Treat Pillow's decompression-bomb warning as an error.
warnings.simplefilter("error", Image.DecompressionBombWarning)

ALLOWED_FORMATS = {"JPEG", "MPO", "PNG", "WEBP", "BMP", "GIF", "TIFF"}
ANALYSIS_MAX = 1024     # longest side of the copy used for analysis / blurring
BLUR_CELLS = 10         # colour cells kept across the long side of a blurred image
MAX_ASPECT = 15.0       # Telegram rejects photos beyond a 20:1 ratio


class UnsupportedImage(Exception):
    """Not an image in an allowed format."""


class CorruptImage(Exception):
    """Looks like an allowed image but cannot be decoded."""


class SuspiciousImage(Exception):
    """Decoding would be unsafe (e.g. decompression bomb)."""


def _sample_indices(total: int, limit: int) -> list[int]:
    if total <= limit:
        return list(range(total))
    step = (total - 1) / (limit - 1) if limit > 1 else 0
    return sorted({round(i * step) for i in range(limit)})


def _normalize(frame: Image.Image) -> Image.Image:
    has_alpha = (
        frame.mode in ("RGBA", "LA", "PA", "La", "RGBa")
        or "transparency" in frame.info
    )
    if has_alpha:
        frame = frame.convert("RGBA")
    elif frame.mode.startswith(("I", "F")):
        frame = frame.convert("I").point(lambda v: v * (1 / 256.0)).convert("L").convert("RGB")
    elif frame.mode != "RGB":
        frame = frame.convert("RGB")
    frame.thumbnail((ANALYSIS_MAX, ANALYSIS_MAX), Image.Resampling.BILINEAR)
    return frame


def load_frames(path: Path, max_pixels: int, max_frames: int) -> list[Image.Image]:
    """Decode every frame or fail closed if the frame count exceeds the limit."""
    try:
        with Image.open(path) as img:
            if img.format not in ALLOWED_FORMATS:
                raise UnsupportedImage(str(img.format))
            width, height = img.size
            if width < 1 or height < 1 or width * height > max_pixels:
                raise SuspiciousImage("image dimensions out of range")
            total = max(1, int(getattr(img, "n_frames", 1)))
            if total > max_frames:
                raise SuspiciousImage("too many frames to verify every frame")
            frames: list[Image.Image] = []
            for pos, idx in enumerate(_sample_indices(total, max_frames)):
                if idx > 0 or total > 1:
                    img.seek(idx)
                if pos == 0 and img.format in ("JPEG", "MPO"):
                    img.draft("RGB", (ANALYSIS_MAX, ANALYSIS_MAX))
                frame = ImageOps.exif_transpose(img.copy())
                frames.append(_normalize(frame))
            if not frames:
                raise CorruptImage("no frames")
            return frames
    except (UnsupportedImage, SuspiciousImage, CorruptImage):
        raise
    except Image.UnidentifiedImageError as exc:
        raise UnsupportedImage("unidentified image") from exc
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise SuspiciousImage("decompression bomb") from exc
    except (OSError, SyntaxError, ValueError, EOFError, OverflowError) as exc:
        raise CorruptImage(type(exc).__name__) from exc


def flatten(frame: Image.Image, background: tuple[int, int, int]) -> Image.Image:
    """Composite onto a solid background (no-op conversion for opaque images)."""
    if frame.mode == "RGBA":
        canvas = Image.new("RGB", frame.size, background)
        canvas.paste(frame, mask=frame.getchannel("A"))
        return canvas
    return frame.convert("RGB")


def variants(frame: Image.Image) -> list[Image.Image]:
    """Images a viewer could actually see: both light and dark backgrounds for alpha."""
    if frame.mode == "RGBA":
        return [flatten(frame, (255, 255, 255)), flatten(frame, (0, 0, 0))]
    return [frame]


def _limit_aspect(img: Image.Image) -> Image.Image:
    w, h = img.size
    long_side, short_side = max(w, h), min(w, h)
    if long_side / short_side <= MAX_ASPECT:
        return img
    target_short = int(long_side / MAX_ASPECT) + 1
    fill = img.resize((1, 1), Image.Resampling.BOX).getpixel((0, 0))
    size = (long_side, target_short) if w >= h else (target_short, long_side)
    canvas = Image.new("RGB", size, fill)
    canvas.paste(img, ((size[0] - w) // 2, (size[1] - h) // 2))
    return canvas


def irreversible_blur(frame: Image.Image) -> bytes:
    """Return a JPEG of the frame reduced to ~BLUR_CELLS colour cells, then blurred.

    The block-average downsample discards almost all information, so the
    result cannot be sharpened back. A fresh image is encoded: no EXIF or
    any other metadata is carried over.
    """
    rgb = flatten(frame, (255, 255, 255))
    width, height = rgb.size
    long_side = max(width, height)
    small = rgb.resize(
        (
            max(1, round(width * BLUR_CELLS / long_side)),
            max(1, round(height * BLUR_CELLS / long_side)),
        ),
        Image.Resampling.BOX,
    )
    smooth = small.resize((width, height), Image.Resampling.BICUBIC)
    smooth = smooth.filter(ImageFilter.GaussianBlur(radius=max(3.0, long_side / BLUR_CELLS)))
    smooth = _limit_aspect(smooth)
    out = io.BytesIO()
    smooth.save(out, format="JPEG", quality=85, optimize=True)
    return out.getvalue()


def censored_placeholder() -> bytes:
    """Independent transparent PNG: contains no pixels from the input."""
    out = io.BytesIO()
    Image.new("RGBA", (640, 640), (0, 0, 0, 0)).save(out, format="PNG", optimize=True)
    return out.getvalue()


def safe_transparency(frame: Image.Image, percent: int) -> bytes:
    """Render a previously verified safe frame as a new PNG."""
    if not 10 <= percent <= 100:
        raise ValueError("transparency must be 10–100")
    out = io.BytesIO()
    if percent == 100:
        result = Image.new("RGBA", frame.size, (0, 0, 0, 0))
    else:
        rgb = flatten(frame, (255, 255, 255))
        result = Image.new("RGBA", rgb.size)
        result.paste(rgb)
        result.putalpha(round(255 * (100 - percent) / 100))
    result.save(out, format="PNG")
    return out.getvalue()
