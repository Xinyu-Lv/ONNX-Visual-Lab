"""Tensor conversion, indexing, formatting, and seeded generation helpers."""

from __future__ import annotations

from typing import Any
import numpy as np

from .types import TensorData, TensorRole

MAX_INTERACTIVE_ELEMENTS = 256
MAX_ANIMATION_STEPS = 128

DTYPE_TO_NUMPY: dict[str, Any] = {
    "FLOAT": np.float32,
    "FLOAT16": np.float16,
    "DOUBLE": np.float64,
    "INT8": np.int8,
    "UINT8": np.uint8,
    "INT16": np.int16,
    "UINT16": np.uint16,
    "INT32": np.int32,
    "UINT32": np.uint32,
    "INT64": np.int64,
    "UINT64": np.uint64,
    "BOOL": np.bool_,
}

DTYPE_BYTE_SIZE: dict[str, int] = {
    "FLOAT": 4,
    "FLOAT16": 2,
    "DOUBLE": 8,
    "INT8": 1,
    "UINT8": 1,
    "INT16": 2,
    "UINT16": 2,
    "INT32": 4,
    "UINT32": 4,
    "INT64": 8,
    "UINT64": 8,
    "BOOL": 1,
}

ONNX_ELEM_TYPE_TO_STR: dict[int, str] = {
    1: "FLOAT",
    2: "UINT8",
    3: "INT8",
    4: "UINT16",
    5: "INT16",
    6: "INT32",
    7: "INT64",
    9: "BOOL",
    10: "FLOAT16",
    11: "DOUBLE",
    12: "UINT32",
    13: "UINT64",
}

STR_TO_ONNX_ELEM_TYPE: dict[str, int] = {v: k for k, v in ONNX_ELEM_TYPE_TO_STR.items()}


def normalize_dtype(dtype: str | None) -> str:
    if not dtype:
        return "FLOAT"
    up = dtype.strip().upper()
    aliases = {
        "FLOAT32": "FLOAT",
        "FP32": "FLOAT",
        "FP16": "FLOAT16",
        "HALF": "FLOAT16",
        "FLOAT64": "DOUBLE",
        "FP64": "DOUBLE",
        "S8": "INT8",
        "U8": "UINT8",
        "I32": "INT32",
        "I64": "INT64",
        "BOOLEAN": "BOOL",
    }
    return aliases.get(up, up if up in DTYPE_TO_NUMPY else "FLOAT")


def np_dtype_of(dtype: str) -> Any:
    return DTYPE_TO_NUMPY.get(normalize_dtype(dtype), np.float32)


def is_float_dtype(dtype: str) -> bool:
    return normalize_dtype(dtype) in ("FLOAT", "FLOAT16", "DOUBLE")


def is_int_dtype(dtype: str) -> bool:
    return normalize_dtype(dtype) in ("INT8", "UINT8", "INT16", "UINT16", "INT32", "UINT32", "INT64", "UINT64")


def clean_scalar(val: Any, dtype: str = "FLOAT") -> float | int | bool:
    d = normalize_dtype(dtype)
    if d == "BOOL":
        return bool(val)
    if is_int_dtype(d):
        return int(val)
    f = float(val)
    if d == "FLOAT16":
        return round(float(np.float16(f)), 6)
    return round(f, 6) if abs(f) < 1e12 else f


def compute_linear_index(coords: list[int], shape: list[int]) -> int:
    idx = 0
    stride = 1
    for c, s in zip(reversed(coords), reversed(shape)):
        idx += c * stride
        stride *= s
    return idx


def coords_from_linear(linear: int, shape: list[int]) -> list[int]:
    if not shape:
        return []
    coords = [0] * len(shape)
    rem = linear
    for i in range(len(shape) - 1, -1, -1):
        dim = max(shape[i], 1)
        coords[i] = rem % dim
        rem //= dim
    return coords


def ndarray_to_tensor_data(
    name: str,
    arr: np.ndarray,
    dtype_str: str | None = None,
    role: TensorRole = "input",
    description_zh: str = "",
) -> TensorData:
    d = normalize_dtype(dtype_str) if dtype_str else numpy_to_dtype_str(arr.dtype)
    casted = arr.astype(np_dtype_of(d))
    shape = [int(x) for x in casted.shape]
    if casted.ndim == 0:
        flat_vals = [clean_scalar(casted.item(), d)]
        nested = flat_vals[0]
    else:
        flat_vals = [clean_scalar(x, d) for x in casted.reshape(-1).tolist()]
        nested = _clean_nested(casted.tolist(), d)
    return TensorData(
        name=name,
        shape=shape,
        dtype=d,
        role=role,
        data=nested,
        flat=flat_vals,
        size=int(casted.size),
        description_zh=description_zh,
    )


def _clean_nested(obj: Any, dtype: str) -> Any:
    if isinstance(obj, list):
        return [_clean_nested(x, dtype) for x in obj]
    return clean_scalar(obj, dtype)


def numpy_to_dtype_str(dt: np.dtype) -> str:
    mapping = {
        np.dtype(np.float32): "FLOAT",
        np.dtype(np.float16): "FLOAT16",
        np.dtype(np.float64): "DOUBLE",
        np.dtype(np.int8): "INT8",
        np.dtype(np.uint8): "UINT8",
        np.dtype(np.int16): "INT16",
        np.dtype(np.uint16): "UINT16",
        np.dtype(np.int32): "INT32",
        np.dtype(np.uint32): "UINT32",
        np.dtype(np.int64): "INT64",
        np.dtype(np.uint64): "UINT64",
        np.dtype(np.bool_): "BOOL",
    }
    return mapping.get(np.dtype(dt), "FLOAT")


def tensor_data_to_ndarray(td: TensorData | dict[str, Any]) -> np.ndarray:
    if isinstance(td, dict):
        shape = [int(s) for s in td.get("shape", [])]
        dtype = normalize_dtype(td.get("dtype", "FLOAT"))
        flat = td.get("flat")
        data = td.get("data")
    else:
        shape = [int(s) for s in td.shape]
        dtype = normalize_dtype(td.dtype)
        flat = td.flat
        data = td.data

    np_dt = np_dtype_of(dtype)
    if flat is not None and len(flat) > 0:
        arr = np.array(flat, dtype=np_dt)
        expected = int(np.prod(shape)) if shape else 1
        if arr.size == expected:
            return arr.reshape(shape) if shape else arr.reshape(())
    if data is not None:
        arr = np.array(data, dtype=np_dt)
        expected = int(np.prod(shape)) if shape else 1
        if arr.size == expected:
            return arr.reshape(shape) if shape else arr.reshape(())
    return np.zeros(shape, dtype=np_dt)


def generate_tensor_values(
    shape: list[int],
    dtype: str,
    mode: str,
    seed: int = 42,
    low: float = -5.0,
    high: float = 5.0,
) -> np.ndarray:
    d = normalize_dtype(dtype)
    np_dt = np_dtype_of(d)
    total = int(np.prod(shape)) if shape else 1
    rng = np.random.default_rng(seed)

    if mode == "zeros":
        return np.zeros(shape, dtype=np_dt)
    if mode == "ones":
        return np.ones(shape, dtype=np_dt)
    if mode == "sequential":
        if d == "BOOL":
            arr = np.array([(i % 2 == 0) for i in range(total)], dtype=np.bool_)
        elif is_int_dtype(d):
            arr = np.arange(1, total + 1, dtype=np.int64).astype(np_dt)
        else:
            arr = np.arange(1, total + 1, dtype=np.float32).astype(np_dt)
        return arr.reshape(shape)
    if mode == "random_int":
        lo = int(np.floor(low))
        hi = int(np.ceil(high))
        if hi <= lo:
            hi = lo + 1
        if d == "BOOL":
            arr = rng.integers(0, 2, size=total).astype(np.bool_)
        else:
            arr = rng.integers(lo, hi + 1, size=total).astype(np_dt)
        return arr.reshape(shape)
    if mode == "random_float":
        if d == "BOOL":
            arr = rng.integers(0, 2, size=total).astype(np.bool_)
        elif is_int_dtype(d):
            arr = rng.integers(int(low), max(int(low) + 1, int(high) + 1), size=total).astype(np_dt)
        else:
            arr = np.round(rng.uniform(low, high, size=total), 2).astype(np_dt)
        return arr.reshape(shape)
    return np.arange(1, total + 1, dtype=np_dt).reshape(shape)


def shape_str(shape: list[int | str]) -> str:
    return "[" + ", ".join(str(x) for x in shape) + "]"


def trace_key(tensor_id: str, coords: list[int]) -> str:
    return f"{tensor_id}:" + ",".join(str(c) for c in coords)
