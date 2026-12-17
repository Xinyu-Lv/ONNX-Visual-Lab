"""ONNX file parser with safe external data handling, metadata extraction, and in-memory store."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any
import uuid

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper

from ..core.tensor_utils import DTYPE_BYTE_SIZE, ONNX_ELEM_TYPE_TO_STR, clean_scalar
from ..core.types import ModelSummary, TensorValueInfo


class ModelParseError(Exception):
    """Readable Chinese error when parsing invalid or corrupted ONNX files."""


@dataclass
class LoadedModel:
    model_id: str
    filename: str
    base_dir: str
    model_proto: onnx.ModelProto
    opset_imports: dict[str, int]
    default_opset: int
    tensor_map: dict[str, TensorValueInfo] = field(default_factory=dict)
    initializer_protos: dict[str, onnx.TensorProto] = field(default_factory=dict)
    missing_external_files: list[str] = field(default_factory=list)
    external_files_loaded: list[str] = field(default_factory=list)
    warnings_zh: list[str] = field(default_factory=list)
    has_dynamic_shapes: bool = False


_MODELS: dict[str, LoadedModel] = {}


def get_loaded_model(model_id: str) -> LoadedModel | None:
    return _MODELS.get(model_id)


def close_loaded_model(model_id: str) -> bool:
    return _MODELS.pop(model_id, None) is not None


def _tensor_shape_dtype_from_vi(vi: onnx.ValueInfoProto) -> tuple[list[int | str], str, bool]:
    tt = vi.type.tensor_type
    if not tt.HasField("elem_type") and not tt.HasField("shape"):
        return [], "UNKNOWN", False
    dtype = ONNX_ELEM_TYPE_TO_STR.get(tt.elem_type, "UNKNOWN")
    if not tt.HasField("shape"):
        return [], dtype, False
    dims: list[int | str] = []
    has_dyn = False
    for d in tt.shape.dim:
        if d.HasField("dim_value") and d.dim_value > 0:
            dims.append(int(d.dim_value))
        elif d.HasField("dim_param") and d.dim_param:
            dims.append(str(d.dim_param))
            has_dyn = True
        elif d.HasField("dim_value") and d.dim_value == 0:
            dims.append(0)
        else:
            dims.append("?")
            has_dyn = True
    return dims, dtype, has_dyn


def _safe_preview_from_tensor_proto(tp: onnx.TensorProto, base_dir: str) -> list[Any] | None:
    total = int(np.prod(tp.dims)) if tp.dims else 1
    if total > 4096:
        return None
    is_ext = tp.data_location == TensorProto.EXTERNAL
    if is_ext:
        loc = ""
        for entry in tp.external_data:
            if entry.key == "location":
                loc = entry.value
                break
        if not loc:
            return None
        safe_path = Path(base_dir) / Path(loc).name
        if not safe_path.exists():
            alt_path = Path(base_dir) / loc
            if not alt_path.exists():
                return None
            safe_path = alt_path
        # Only load small external tensors safely
        try:
            from onnx.external_data_helper import load_external_data_for_tensor
            clone = onnx.TensorProto()
            clone.CopyFrom(tp)
            load_external_data_for_tensor(clone, str(safe_path.parent))
            arr = numpy_helper.to_array(clone)
        except Exception:
            return None
    else:
        try:
            arr = numpy_helper.to_array(tp)
        except Exception:
            return None
    dtype = ONNX_ELEM_TYPE_TO_STR.get(tp.data_type, "FLOAT")
    flat = arr.reshape(-1)[:16].tolist()
    return [clean_scalar(v, dtype) for v in flat]


def parse_onnx_file(onnx_path: str, filename: str | None = None) -> LoadedModel:
    path_obj = Path(onnx_path)
    if not path_obj.exists():
        raise ModelParseError(f"找不到模型文件：{onnx_path}")

    try:
        model = onnx.load(str(path_obj), load_external_data=False)
    except Exception as exc:
        raise ModelParseError(f"无法解析 ONNX 文件（可能已损坏或不是有效的 protobuf 模型）：{exc}") from exc

    if not model.HasField("graph"):
        raise ModelParseError("ONNX 文件缺少 GraphProto 计算图定义。")

    base_dir = str(path_obj.parent)
    opset_imports: dict[str, int] = {}
    for imp in model.opset_import:
        dom = imp.domain or "ai.onnx"
        opset_imports[dom] = int(imp.version)
    default_opset = opset_imports.get("ai.onnx", opset_imports.get("", 18))

    tensor_map: dict[str, TensorValueInfo] = {}
    initializer_protos: dict[str, onnx.TensorProto] = {}
    missing_ext: set[str] = set()
    loaded_ext: set[str] = set()
    warnings_zh: list[str] = []
    has_dyn = False

    # 1. Initializers
    for init in model.graph.initializer:
        initializer_protos[init.name] = init
        dtype = ONNX_ELEM_TYPE_TO_STR.get(init.data_type, "UNKNOWN")
        dims: list[int | str] = [int(d) for d in init.dims]
        if init.data_location == TensorProto.EXTERNAL:
            loc = ""
            for entry in init.external_data:
                if entry.key == "location":
                    loc = entry.value
                    break
            if loc:
                cand1 = Path(base_dir) / loc
                cand2 = Path(base_dir) / Path(loc).name
                if cand1.exists() or cand2.exists():
                    loaded_ext.add(Path(loc).name)
                else:
                    missing_ext.add(loc)
        preview = _safe_preview_from_tensor_proto(init, base_dir)
        tensor_map[init.name] = TensorValueInfo(
            name=init.name,
            shape=dims,
            dtype=dtype,
            shape_source="file_declared",
            is_initializer=True,
            preview_values=preview,
        )

    # 2. Constant nodes can also carry preview values
    for node in model.graph.node:
        if node.op_type == "Constant" and node.output:
            out_name = node.output[0]
            for attr in node.attribute:
                if attr.name == "value" and attr.HasField("t"):
                    tp = attr.t
                    dtype = ONNX_ELEM_TYPE_TO_STR.get(tp.data_type, "UNKNOWN")
                    dims = [int(d) for d in tp.dims]
                    preview = _safe_preview_from_tensor_proto(tp, base_dir)
                    tensor_map[out_name] = TensorValueInfo(
                        name=out_name,
                        shape=dims,
                        dtype=dtype,
                        shape_source="file_declared",
                        is_initializer=True,
                        preview_values=preview,
                    )

    # 3. Graph inputs, outputs, value_info
    for vi in list(model.graph.input) + list(model.graph.value_info) + list(model.graph.output):
        if not vi.name:
            continue
        dims, dtype, vi_dyn = _tensor_shape_dtype_from_vi(vi)
        if vi_dyn:
            has_dyn = True
        existing = tensor_map.get(vi.name)
        if existing and existing.is_initializer:
            if not existing.shape and dims:
                existing.shape = dims
            if existing.dtype == "UNKNOWN" and dtype != "UNKNOWN":
                existing.dtype = dtype
        else:
            src = "file_declared" if dims else "unknown"
            tensor_map[vi.name] = TensorValueInfo(
                name=vi.name,
                shape=dims,
                dtype=dtype,
                shape_source=src,
                is_initializer=False,
            )

    if missing_ext:
        warnings_zh.append(
            f"检测到缺失的外部权重文件：{', '.join(sorted(missing_ext))}。已保留完整网络结构供查看与教学适配，但无法读取原始外部权重数值。"
        )
    if has_dyn:
        warnings_zh.append("模型包含动态维度或未知维度（符号名 / ?），已保留原样，未将其假定为 1；可在节点或模型输入处临时指定尺寸以运行静态形状推导。")

    model_id = uuid.uuid4().hex[:12]
    loaded = LoadedModel(
        model_id=model_id,
        filename=filename or path_obj.name,
        base_dir=base_dir,
        model_proto=model,
        opset_imports=opset_imports,
        default_opset=default_opset,
        tensor_map=tensor_map,
        initializer_protos=initializer_protos,
        missing_external_files=sorted(missing_ext),
        external_files_loaded=sorted(loaded_ext),
        warnings_zh=warnings_zh,
        has_dynamic_shapes=has_dyn,
    )
    _MODELS[model_id] = loaded
    return loaded


def build_model_summary(loaded: LoadedModel) -> ModelSummary:
    g = loaded.model_proto.graph
    init_names = {i.name for i in g.initializer}
    inputs = [loaded.tensor_map.get(vi.name, TensorValueInfo(name=vi.name)) for vi in g.input if vi.name not in init_names]
    outputs = [loaded.tensor_map.get(vi.name, TensorValueInfo(name=vi.name)) for vi in g.output]

    op_counts = dict(Counter(n.op_type for n in g.node).most_common())
    total_bytes = 0
    for init in g.initializer:
        dt = ONNX_ELEM_TYPE_TO_STR.get(init.data_type, "FLOAT")
        b = DTYPE_BYTE_SIZE.get(dt, 4)
        elems = int(np.prod(init.dims)) if init.dims else 1
        total_bytes += elems * b

    return ModelSummary(
        model_id=loaded.model_id,
        filename=loaded.filename,
        ir_version=int(loaded.model_proto.ir_version),
        producer_name=loaded.model_proto.producer_name or "",
        producer_version=loaded.model_proto.producer_version or "",
        opset_imports=loaded.opset_imports,
        node_count=len(g.node),
        initializer_count=len(g.initializer),
        initializer_total_bytes=total_bytes,
        inputs=inputs,
        outputs=outputs,
        op_counts=op_counts,
        missing_external_files=loaded.missing_external_files,
        external_files_loaded=loaded.external_files_loaded,
        warnings_zh=loaded.warnings_zh,
        has_dynamic_shapes=loaded.has_dynamic_shapes,
    )
