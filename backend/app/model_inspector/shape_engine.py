"""On-demand ONNX shape inference supporting user overrides without mutating original models."""

from __future__ import annotations

import copy
from typing import Any
import onnx
from onnx import shape_inference

from ..core.tensor_utils import ONNX_ELEM_TYPE_TO_STR
from ..core.types import TensorValueInfo
from .parser import LoadedModel


def run_shape_inference(
    loaded: LoadedModel,
    input_overrides: dict[str, list[int]] | None = None,
) -> tuple[bool, str, dict[str, TensorValueInfo]]:
    """Run ONNX shape inference on a copy of the model, preserving shape provenance."""
    cloned = copy.deepcopy(loaded.model_proto)
    override_map = input_overrides or {}

    # Apply temporary user shape overrides on graph inputs
    for vi in cloned.graph.input:
        if vi.name in override_map:
            new_dims = override_map[vi.name]
            tt = vi.type.tensor_type
            tt.shape.ClearField("dim")
            for val in new_dims:
                d = tt.shape.dim.add()
                if isinstance(val, int) and val > 0:
                    d.dim_value = int(val)
                else:
                    d.dim_param = "?"

    try:
        inferred = shape_inference.infer_shapes(cloned, check_type=False, strict_mode=False)
    except Exception as exc:
        return False, f"ONNX 静态形状推导失败（已保留原有声明形状）：{exc}", loaded.tensor_map

    # Merge inferred value_info / outputs without clobbering initializer previews
    updated = 0
    for vi in list(inferred.graph.input) + list(inferred.graph.value_info) + list(inferred.graph.output):
        if not vi.name:
            continue
        tt = vi.type.tensor_type
        if not tt.HasField("shape"):
            continue
        dims: list[int | str] = []
        for d in tt.shape.dim:
            if d.HasField("dim_value") and d.dim_value > 0:
                dims.append(int(d.dim_value))
            elif d.HasField("dim_param") and d.dim_param:
                dims.append(str(d.dim_param))
            elif d.HasField("dim_value") and d.dim_value == 0:
                dims.append(0)
            else:
                dims.append("?")
        dtype = ONNX_ELEM_TYPE_TO_STR.get(tt.elem_type, "UNKNOWN")
        prev = loaded.tensor_map.get(vi.name)
        if prev and prev.is_initializer:
            continue

        if vi.name in override_map:
            source = "user_override"
        elif prev and prev.shape and prev.shape == dims and prev.shape_source == "file_declared":
            source = "file_declared"
        elif dims:
            source = "static_inferred"
            updated += 1
        else:
            source = "unknown"

        loaded.tensor_map[vi.name] = TensorValueInfo(
            name=vi.name,
            shape=dims,
            dtype=dtype if dtype != "UNKNOWN" else (prev.dtype if prev else "UNKNOWN"),
            shape_source=source,
            is_initializer=False,
        )

    msg = f"已完成静态形状推导（更新/确认 {updated} 个中间与输出张量形状）。"
    return True, msg, loaded.tensor_map
