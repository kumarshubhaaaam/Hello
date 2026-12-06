"""Builds tiny ONNX models by hand (raw protobuf), without the ``onnx`` package.

TEST FIXTURE ONLY. The model is a deterministic stand-in for OpenNSFW: its
"nsfw" probability is a sigmoid of (R - B - 50) * 0.04, computed on the same
BGR/mean-subtracted tensor the real model receives. It lets the whole
pipeline run against a real ONNX Runtime session using safe, synthetic
colour images, with no explicit content involved.
"""
from __future__ import annotations

import struct

_MEAN_B, _MEAN_R = 104.0, 123.0
K = 0.04
CENTER = 50.0


def _varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _key(field: int, wire: int) -> bytes:
    return _varint((field << 3) | wire)


def _ld(field: int, data: bytes) -> bytes:
    return _key(field, 2) + _varint(len(data)) + data


def _vi(field: int, n: int) -> bytes:
    return _key(field, 0) + _varint(n)


def _s(field: int, text: str) -> bytes:
    return _ld(field, text.encode())


def _tensor(name: str, dims: list[int], values: list[float]) -> bytes:
    raw = struct.pack(f"<{len(values)}f", *values)
    return b"".join(_vi(1, d) for d in dims) + _vi(2, 1) + _s(8, name) + _ld(9, raw)


def _value_info(name: str, dims: list[int | None]) -> bytes:
    dim_msgs = b"".join(
        _ld(1, _vi(1, d) if d is not None else _s(2, "N")) for d in dims
    )
    tensor_type = _vi(1, 1) + _ld(2, dim_msgs)
    return _s(1, name) + _ld(2, _ld(1, tensor_type))


def _node(op: str, inputs: list[str], outputs: list[str], attrs: list[bytes] | None = None) -> bytes:
    body = b"".join(_s(1, i) for i in inputs) + b"".join(_s(2, o) for o in outputs)
    body += _s(3, f"{op}_{outputs[0]}") + _s(4, op)
    body += b"".join(_ld(5, a) for a in (attrs or []))
    return body


def _attr_ints(name: str, values: list[int]) -> bytes:
    return _s(1, name) + _vi(20, 7) + b"".join(_vi(8, v) for v in values)


def _attr_int(name: str, value: int) -> bytes:
    return _s(1, name) + _vi(20, 2) + _vi(3, value)


def build_model(layout: str = "NHWC", size: int = 224, nsfw_output: bool = True) -> bytes:
    """layout: 'NHWC' or 'NCHW'."""
    if layout == "NHWC":
        in_dims, axes = [None, size, size, 3], [1, 2]
    else:
        in_dims, axes = [None, 3, size, size], [2, 3]
    # channels arrive as (B', G', R') = (B-104, G-117, R-123)
    # logit(nsfw) - logit(sfw) = K * (R - B - CENTER) = K * (R' - B') + K * (19 - CENTER)
    weights = [0.0, -K, 0.0, 0.0, 0.0, K]  # [3 x 2], row-major
    bias = [0.0, K * ((_MEAN_R - _MEAN_B) - CENTER)]
    nodes = [
        _node("ReduceMean", ["input", ], ["pooled"], [_attr_ints("axes", axes), _attr_int("keepdims", 0)]),
        _node("MatMul", ["pooled", "W"], ["z"]),
        _node("Add", ["z", "B"], ["z2"]),
        _node("Softmax", ["z2"], ["prob"], [_attr_int("axis", 1)]),
    ]
    graph = b"".join(_ld(1, n) for n in nodes) + _s(2, "fixture")
    graph += _ld(5, _tensor("W", [3, 2], weights)) + _ld(5, _tensor("B", [2], bias))
    graph += _ld(11, _value_info("input", in_dims)) + _ld(12, _value_info("prob", [None, 2]))
    opset = _s(1, "") + _vi(2, 13)
    return _vi(1, 8) + _s(2, "fixture") + _ld(7, graph) + _ld(8, opset)
