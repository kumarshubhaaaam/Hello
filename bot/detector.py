"""OpenNSFW inference with ONNX Runtime (CPU only)."""
from __future__ import annotations

import io
import logging
import math
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

log = logging.getLogger(__name__)

# Yahoo open_nsfw (Caffe) preprocessing constants.
_MEAN_BGR = np.array([104.0, 117.0, 123.0], dtype=np.float32)
_DEFAULT_CROP = 224
_RESIZE_RATIO = 256 / 224
_JPEG_QUALITY = 75


class DetectorError(RuntimeError):
    """Model could not be loaded, or produced an unusable result."""


class NSFWDetector:
    """Loads the model once; ``score`` is thread-safe."""

    def __init__(self, model_path: str | Path, threads: int = 1) -> None:
        path = Path(model_path)
        if not path.is_file():
            raise DetectorError(f"model file not found: {path}")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, threads)
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # Keep memory flat on small VPSes: no arena that grows and never shrinks.
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_pattern = False
        opts.log_severity_level = 3
        try:
            self._session = ort.InferenceSession(
                str(path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
        except Exception as exc:  # noqa: BLE001
            raise DetectorError(f"cannot load ONNX model: {exc}") from exc

        inputs = self._session.get_inputs()
        if len(inputs) != 1:
            raise DetectorError(f"expected a single model input, found {len(inputs)}")
        self._input_name = inputs[0].name
        self._layout, self._crop = self._inspect_input(inputs[0].shape)
        self._resize = round(self._crop * _RESIZE_RATIO)
        log.info("model loaded (layout=%s, input=%d px)", self._layout, self._crop)

    @staticmethod
    def _inspect_input(shape) -> tuple[str, int]:
        if len(shape) != 4:
            raise DetectorError(f"unexpected model input shape: {shape}")
        dims = [d if isinstance(d, int) else None for d in shape]
        if dims[3] == 3:
            layout, h, w = "NHWC", dims[1], dims[2]
        elif dims[1] == 3:
            layout, h, w = "NCHW", dims[2], dims[3]
        else:  # dynamic channel dimension: TF-converted models are NHWC
            layout, h, w = "NHWC", dims[1], dims[2]
        if h is not None and w is not None and h != w:
            raise DetectorError("non-square model input is not supported")
        return layout, (h or w or _DEFAULT_CROP)

    def _preprocess(self, image: Image.Image) -> np.ndarray:
        rgb = image.convert("RGB").resize(
            (self._resize, self._resize), Image.Resampling.BILINEAR
        )
        # Reference pipeline round-trips through JPEG before cropping.
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=_JPEG_QUALITY)
        buf.seek(0)
        with Image.open(buf) as jpeg:
            rgb = jpeg.convert("RGB")
        off = (self._resize - self._crop) // 2
        rgb = rgb.crop((off, off, off + self._crop, off + self._crop))
        arr = np.asarray(rgb, dtype=np.float32)[:, :, ::-1]  # RGB -> BGR
        arr = arr - _MEAN_BGR
        if self._layout == "NCHW":
            arr = arr.transpose(2, 0, 1)
        return np.ascontiguousarray(arr[None, ...], dtype=np.float32)

    @staticmethod
    def _parse(raw) -> float:
        flat = np.asarray(raw, dtype=np.float64).reshape(-1)
        if not np.all(np.isfinite(flat)):
            raise DetectorError("model produced a non-finite output")
        if flat.size == 2:
            if flat.min() < 0.0 or flat.max() > 1.0 or abs(flat.sum() - 1.0) > 1e-3:
                e = np.exp(flat - flat.max())
                flat = e / e.sum()
            value = float(flat[1])
        elif flat.size == 1:
            value = float(flat[0])
            if value < 0.0 or value > 1.0:
                if value >= 0:
                    value = 1.0 / (1.0 + math.exp(-value))
                else:
                    ev = math.exp(value)
                    value = ev / (1.0 + ev)
        else:
            raise DetectorError(f"unexpected model output size: {flat.size}")
        return min(1.0, max(0.0, value))

    def score(self, image: Image.Image) -> float:
        """Return P(nsfw) in [0, 1]."""
        tensor = self._preprocess(image)
        outputs = self._session.run(None, {self._input_name: tensor})
        return self._parse(outputs[0])

    def self_test(self) -> float:
        """Run one inference on a neutral image; raises if the model is unusable."""
        return self.score(Image.new("RGB", (300, 300), (128, 128, 128)))
