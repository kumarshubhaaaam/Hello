import io

import numpy as np
import pytest
from PIL import Image

from bot.detector import DetectorError, NSFWDetector
from bot.pipeline import Limits, Outcome, Thresholds, moderate_file
from conftest import BLOCK_RGB, BLUR_RGB, SAFE_RGB, make_png
from onnx_fixture import build_model

TH = Thresholds(0.30, 0.80)
LIM = Limits(max_pixels=4_000_000, max_frames=5)


def run(path, detector, th=TH, lim=LIM):
    return moderate_file(path, detector, th, lim)


def test_scores_are_ordered_and_in_range(detector):
    scores = [detector.score(Image.new("RGB", (300, 300), c)) for c in (SAFE_RGB, BLUR_RGB, BLOCK_RGB)]
    assert all(0.0 <= s <= 1.0 for s in scores)
    assert scores[0] < 0.05 < 0.3 < scores[1] < 0.8 < scores[2]


def test_nchw_model_gives_same_scores(tmp_path, detector):
    p = tmp_path / "nchw.onnx"
    p.write_bytes(build_model("NCHW"))
    other = NSFWDetector(p)
    for c in (SAFE_RGB, BLUR_RGB, BLOCK_RGB):
        img = Image.new("RGB", (300, 300), c)
        assert other.score(img) == pytest.approx(detector.score(img), abs=1e-4)


def test_verdicts(detector, write_img):
    assert run(write_img(make_png(SAFE_RGB)), detector).outcome == Outcome.SAFE
    blur = run(write_img(make_png(BLUR_RGB)), detector)
    assert blur.outcome == Outcome.BLURRED and blur.blurred
    block = run(write_img(make_png(BLOCK_RGB)), detector)
    assert block.outcome == Outcome.BLOCKED and block.blurred is None


def test_sensitivity_changes_verdict(detector, write_img):
    p = write_img(make_png(BLUR_RGB))  # p ~ 0.6
    assert run(p, detector, Thresholds(0.5, 0.9)).outcome == Outcome.BLURRED   # low
    assert run(p, detector, Thresholds(0.15, 0.55)).outcome == Outcome.BLOCKED  # stricter
    assert run(p, detector, Thresholds(0.7, 0.95)).outcome == Outcome.SAFE


def test_jpeg_png_webp_bmp_tiff_gif_documents(detector, write_img):
    for fmt in ("JPEG", "PNG", "WEBP", "BMP", "TIFF", "GIF"):
        buf = io.BytesIO()
        Image.new("RGB", (200, 150), BLOCK_RGB).save(buf, fmt)
        assert run(write_img(buf.getvalue()), detector).outcome == Outcome.BLOCKED, fmt


def test_blurred_output_properties(detector, write_img):
    buf = io.BytesIO()
    img = Image.new("RGB", (3000, 2000), BLUR_RGB)
    exif = Image.Exif()
    exif[0x010F] = "SecretCameraMaker"
    img.save(buf, "JPEG", exif=exif)
    d = run(write_img(buf.getvalue()), detector, lim=Limits(10_000_000, 5))
    assert d.outcome == Outcome.BLURRED
    out = Image.open(io.BytesIO(d.blurred))
    assert out.format == "PNG"
    assert out.mode == "RGBA"
    assert out.getextrema() == ((0, 0),) * 4
    assert max(out.size) <= 1024
    assert not out.getexif()
    assert b"SecretCameraMaker" not in d.blurred


def _noise_image(seed, size=(400, 300), mean=BLUR_RGB, amp=40):
    rng = np.random.default_rng(seed)
    arr = np.clip(np.array(mean) + rng.integers(-amp, amp + 1, size=(size[1], size[0], 3)), 0, 255)
    img = Image.fromarray(arr.astype("uint8"))
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def _hf_energy(jpeg_bytes):
    a = np.asarray(Image.open(io.BytesIO(jpeg_bytes)).convert("L"), dtype=np.float64)
    return float(np.var(np.diff(a, axis=1)))


def test_blur_is_irreversible(detector, write_img):
    a = run(write_img(_noise_image(1)), detector)
    b = run(write_img(_noise_image(2)), detector)
    assert a.outcome == b.outcome == Outcome.BLURRED
    # Two images that differ in every pixel yield (almost) identical blurs:
    # the fine detail is simply gone, so there is nothing to recover.
    ia = np.asarray(Image.open(io.BytesIO(a.blurred)).convert("RGB"), dtype=np.float64)
    ib = np.asarray(Image.open(io.BytesIO(b.blurred)).convert("RGB"), dtype=np.float64)
    assert np.abs(ia - ib).mean() < 3.0
    assert _hf_energy(a.blurred) < 1.0
    orig = np.asarray(Image.open(io.BytesIO(_noise_image(1))).convert("L"), dtype=np.float64)
    assert float(np.var(np.diff(orig, axis=1))) > 200


def test_blur_keeps_only_coarse_structure(detector, write_img):
    # left half "blur-range" colour, right half blue: only a soft transition survives
    arr = np.zeros((200, 400, 3), dtype="uint8")
    arr[:, :200] = BLUR_RGB
    arr[:, 200:] = (60, 120, 200)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "PNG")
    d = run(write_img(buf.getvalue()), detector, th=Thresholds(0.001, 0.99))
    assert d.outcome == Outcome.BLURRED
    out = np.asarray(Image.open(io.BytesIO(d.blurred)).convert("RGB"), dtype=np.int32)
    row = out[100]
    steps = np.abs(np.diff(row, axis=0)).max()
    assert steps == 0  # transparent replacement carries no input structure


def test_extreme_aspect_ratio_blur_is_sendable(detector, write_img):
    d = run(write_img(make_png(BLUR_RGB, size=(2000, 20))), detector)
    assert d.outcome == Outcome.BLURRED
    w, h = Image.open(io.BytesIO(d.blurred)).size
    assert max(w, h) / min(w, h) <= 20


def test_corrupt_and_unsupported(detector, write_img):
    assert run(write_img(b""), detector).outcome == Outcome.UNSUPPORTED
    assert run(write_img(b"not an image at all" * 50), detector).outcome == Outcome.UNSUPPORTED
    png = make_png(SAFE_RGB, size=(400, 400))
    assert run(write_img(png[: len(png) // 2]), detector).outcome in (Outcome.CORRUPT, Outcome.ERROR)
    pdf = b"%PDF-1.4\n" + b"x" * 500
    assert run(write_img(pdf), detector).outcome == Outcome.UNSUPPORTED
    svg = b"<svg xmlns='http://www.w3.org/2000/svg'><rect/></svg>"
    assert run(write_img(svg), detector).outcome == Outcome.UNSUPPORTED


def test_oversized_dimensions_are_suspicious(detector, write_img):
    p = write_img(make_png(SAFE_RGB, size=(3000, 2000)))  # 6 MP > 4 MP limit
    assert run(p, detector).outcome == Outcome.SUSPICIOUS


def test_animated_gif_scans_all_sampled_frames(detector, write_img):
    frames = [Image.new("RGB", (120, 90), c) for c in (SAFE_RGB, SAFE_RGB, BLOCK_RGB, SAFE_RGB)]
    buf = io.BytesIO()
    frames[0].save(buf, "GIF", save_all=True, append_images=frames[1:], duration=100, loop=0)
    assert run(write_img(buf.getvalue()), detector).outcome == Outcome.BLOCKED


def test_animated_gif_all_safe_is_safe(detector, write_img):
    frames = [Image.new("RGB", (120, 90), SAFE_RGB) for _ in range(3)]
    buf = io.BytesIO()
    frames[0].save(buf, "GIF", save_all=True, append_images=frames[1:], duration=100)
    assert run(write_img(buf.getvalue()), detector).outcome == Outcome.SAFE


def test_alpha_and_palette_modes(detector, write_img):
    assert run(write_img(make_png(BLOCK_RGB + (255,), mode="RGBA")), detector).outcome == Outcome.BLOCKED
    assert run(write_img(make_png((0, 0, 0, 0), mode="RGBA")), detector).outcome == Outcome.SAFE
    buf = io.BytesIO()
    Image.new("P", (80, 80), 0).save(buf, "PNG", transparency=0)
    assert run(write_img(buf.getvalue()), detector).outcome in (Outcome.SAFE, Outcome.BLURRED)
    buf = io.BytesIO()
    Image.new("L", (80, 80), 128).save(buf, "PNG")
    assert run(write_img(buf.getvalue()), detector).outcome == Outcome.SAFE
    buf = io.BytesIO()
    Image.new("I;16", (80, 80), 30000).save(buf, "PNG")
    assert run(write_img(buf.getvalue()), detector).outcome in (Outcome.SAFE, Outcome.BLURRED)


def test_exif_orientation_is_applied(detector, write_img):
    buf = io.BytesIO()
    exif = Image.Exif()
    exif[0x0112] = 6
    Image.new("RGB", (300, 100), BLOCK_RGB).save(buf, "JPEG", exif=exif)
    assert run(write_img(buf.getvalue()), detector).outcome == Outcome.BLOCKED


def test_fail_secure_when_detector_breaks(write_img):
    class Broken:
        def score(self, image):
            raise DetectorError("boom")

    d = moderate_file(write_img(make_png(SAFE_RGB)), Broken(), TH, LIM)
    assert d.outcome == Outcome.ERROR and d.blurred is None


def test_fail_secure_on_nan_output(write_img):
    class NaNDetector:
        def score(self, image):
            return NSFWDetector._parse(np.array([[float("nan"), float("nan")]]))

    d = moderate_file(write_img(make_png(SAFE_RGB)), NaNDetector(), TH, LIM)
    assert d.outcome == Outcome.ERROR


def test_missing_or_invalid_model_refuses_to_load(tmp_path):
    with pytest.raises(DetectorError):
        NSFWDetector(tmp_path / "missing.onnx")
    bad = tmp_path / "bad.onnx"
    bad.write_bytes(b"garbage")
    with pytest.raises(DetectorError):
        NSFWDetector(bad)


def test_parse_variants():
    assert NSFWDetector._parse(np.array([[0.2, 0.8]])) == pytest.approx(0.8)
    assert 0.9 < NSFWDetector._parse(np.array([[0.0, 4.0]])) < 1.0
    assert NSFWDetector._parse(np.array([0.25])) == pytest.approx(0.25)
    assert 0.0 <= NSFWDetector._parse(np.array([-800.0])) < 1e-6
    with pytest.raises(DetectorError):
        NSFWDetector._parse(np.array([1.0, 2.0, 3.0]))


def test_thresholds_validation():
    with pytest.raises(ValueError):
        Thresholds(0.8, 0.3)


def test_transparent_placeholder_independent_of_input():
    from bot.imaging import censored_placeholder
    out = Image.open(io.BytesIO(censored_placeholder()))
    assert out.format == "PNG" and out.mode == "RGBA"
    assert out.getextrema() == ((0, 0),) * 4


def test_unsampled_animation_is_not_returned(detector, write_img):
    frames = [Image.new("RGB", (80, 80), (i * 30, 100, 180)) for i in range(6)]
    buf = io.BytesIO()
    frames[0].save(buf, "GIF", save_all=True, append_images=frames[1:], duration=100)
    assert run(write_img(buf.getvalue()), detector).outcome == Outcome.SUSPICIOUS
