"""Graph builder, node search (including normalized shapes), and detail extractor."""

from __future__ import annotations

from collections import deque
import math
import re
from typing import Any, Literal
import onnx
from onnx import TensorProto, helper

from ..core.registry import list_demo_op_types
from ..core.schema_loader import get_schema_for_op
from ..core.operator_catalog_zh import OPERATOR_ZH_METADATA
from ..core.tensor_utils import DTYPE_BYTE_SIZE, ONNX_ELEM_TYPE_TO_STR, shape_str
from ..core.types import (
    GraphEdgeDTO,
    GraphNodeDTO,
    GraphPayload,
    ModelAttrInfo,
    NodeDetailDTO,
    NodeSearchHit,
    TensorDetailDTO,
    TensorValueInfo,
)
from .parser import LoadedModel

MAX_GRAPH_RENDER_NODES = 160
STR_TO_ONNX_ELEM_TYPE: dict[str, int] = {v: k for k, v in ONNX_ELEM_TYPE_TO_STR.items()}


def normalize_shape_text(text: str) -> str:
    """Normalize '1×4×272×352', '1x4x272x352', '[1, 4, 272, 352]', '1,4,272,352' -> '1x4x272x352'."""
    s = text.strip().lower()
    s = s.replace("×", "x").replace("*", "x")
    s = s.strip("[]()")
    parts = [p.strip() for p in re.split(r"[,x\s]+", s) if p.strip()]
    return "x".join(parts)


def _shape_to_norm(shape: list[int | str]) -> str:
    return "x".join(str(d).lower() for d in shape)


def _node_display_name(idx: int, node: onnx.NodeProto) -> str:
    if node.name:
        return node.name
    return f"#{idx} ({node.op_type})"


def _build_wiring(loaded: LoadedModel) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Map tensor_name -> producer_node_id, and tensor_name -> list[consumer_node_id]."""
    g = loaded.model_proto.graph
    producer: dict[str, str] = {}
    consumers: dict[str, list[str]] = {}
    init_names = {i.name for i in g.initializer}

    for vi in g.input:
        if vi.name and vi.name not in init_names:
            producer[vi.name] = f"__input__:{vi.name}"

    for idx, node in enumerate(g.node):
        nid = f"node_{idx}"
        for out_name in node.output:
            if out_name:
                producer[out_name] = nid
        for in_name in node.input:
            if in_name:
                consumers.setdefault(in_name, []).append(nid)

    return producer, consumers


def build_graph_payload(
    loaded: LoadedModel,
    center_node_id: str | None = None,
    hops: int = 3,
    hide_constants: bool = True,
    view_mode: Literal["full", "neighborhood"] = "full",
) -> GraphPayload:
    g = loaded.model_proto.graph
    demo_ops = set(list_demo_op_types())
    init_names = {i.name for i in g.initializer}
    producer, consumers = _build_wiring(loaded)

    # Identify visible compute nodes
    all_node_ids = [f"node_{i}" for i in range(len(g.node))]
    constant_nodes = sum(1 for n in g.node if n.op_type == "Constant")
    hidden_const_ids = {
        f"node_{i}"
        for i, n in enumerate(g.node)
        if hide_constants and n.op_type == "Constant"
    }
    visible_node_ids = [nid for nid in all_node_ids if nid not in hidden_const_ids]

    windowed = view_mode == "neighborhood"
    window_note = ""
    selected_set: set[str]
    anchor: str | None = center_node_id

    if windowed:
        anchor = center_node_id if (center_node_id and center_node_id not in hidden_const_ids) else (visible_node_ids[0] if visible_node_ids else None)
        selected_set = set()
        if anchor and anchor.startswith("node_"):
            try:
                anchor_idx = int(anchor.split("_")[1])
            except (IndexError, ValueError):
                anchor_idx = -1
            if 0 <= anchor_idx < len(g.node):
                q = deque([(anchor, 0)])
                selected_set.add(anchor)
                while q:
                    cur, dist = q.popleft()
                    if dist >= hops:
                        continue
                    idx = int(cur.split("_")[1])
                    node = g.node[idx]
                    neighbors: list[str] = []
                    for inp in node.input:
                        prod = producer.get(inp)
                        if prod and prod.startswith("node_") and prod not in hidden_const_ids:
                            neighbors.append(prod)
                    for outp in node.output:
                        for cons in consumers.get(outp, []):
                            if cons not in hidden_const_ids:
                                neighbors.append(cons)
                    for nb in neighbors:
                        if nb not in selected_set:
                            selected_set.add(nb)
                            q.append((nb, dist + 1))
                anchor_label = _node_display_name(anchor_idx, g.node[anchor_idx])
                window_note = (
                    f"局部邻域模式：以 {anchor_label} 为中心展示 ±{hops} 跳"
                    f"（{len(selected_set)} / {len(g.node)} 个模型节点）"
                )
        else:
            selected_set = set()
    else:
        selected_set = set(visible_node_ids)

    nodes_dto: list[GraphNodeDTO] = []
    output_to_node_id: dict[str, str] = {}
    included_io: set[str] = set()

    # Build node DTOs
    for idx, node in enumerate(g.node):
        nid = f"node_{idx}"
        if nid not in selected_set:
            continue
        for out_name in node.output:
            if out_name and out_name not in output_to_node_id:
                output_to_node_id[out_name] = nid
        zh_name = OPERATOR_ZH_METADATA.get(node.op_type, {}).get("zh_name", node.op_type)
        status = "demo" if (node.op_type in demo_ops and node.domain in ("", "ai.onnx")) else ("custom" if node.domain not in ("", "ai.onnx", "ai.onnx.ml") else "doc_only")
        first_out = node.output[0] if node.output else ""
        t_info = loaded.tensor_map.get(first_out)
        s_label = shape_str(t_info.shape) if (t_info and t_info.shape) else ""
        nodes_dto.append(
            GraphNodeDTO(
                node_id=nid,
                index=idx,
                name=node.name or "",
                display_name=_node_display_name(idx, node),
                op_type=node.op_type,
                domain=node.domain or "",
                zh_name=zh_name,
                support_status=status,
                inputs=[x for x in node.input if x],
                outputs=[x for x in node.output if x],
                shape_label=s_label,
            )
        )

    edges_dto: list[GraphEdgeDTO] = []
    edge_seen: set[tuple[str, str, str]] = set()

    # Edges connecting into selected nodes
    for idx, node in enumerate(g.node):
        nid = f"node_{idx}"
        if nid not in selected_set:
            continue
        for inp in node.input:
            if not inp or inp in init_names:
                continue
            prod = producer.get(inp)
            if not prod:
                continue
            if prod.startswith("__input__:"):
                if prod not in included_io:
                    included_io.add(prod)
                    t_info = loaded.tensor_map.get(inp)
                    nodes_dto.append(
                        GraphNodeDTO(
                            node_id=prod,
                            index=-1,
                            name=inp,
                            display_name=f"输入: {inp}",
                            op_type="GraphInput",
                            zh_name="模型输入",
                            support_status="doc_only",
                            outputs=[inp],
                            is_io=True,
                            io_kind="input",
                            shape_label=shape_str(t_info.shape) if (t_info and t_info.shape) else "",
                        )
                    )
            elif prod not in selected_set:
                continue

            t_info = loaded.tensor_map.get(inp)
            s_lbl = shape_str(t_info.shape) if (t_info and t_info.shape) else ""
            dt = t_info.dtype if t_info else ""
            ekey = (prod, nid, inp)
            if ekey not in edge_seen:
                edge_seen.add(ekey)
                edges_dto.append(
                    GraphEdgeDTO(
                        id=f"e_{len(edges_dto)}_{prod}_{nid}",
                        source=prod,
                        target=nid,
                        tensor_name=inp,
                        shape_label=s_lbl,
                        dtype=dt,
                    )
                )

    # Graph output nodes
    for vi in g.output:
        if not vi.name:
            continue
        prod = producer.get(vi.name)
        if prod and prod in selected_set:
            out_nid = f"__output__:{vi.name}"
            if out_nid not in included_io:
                included_io.add(out_nid)
                t_info = loaded.tensor_map.get(vi.name)
                nodes_dto.append(
                    GraphNodeDTO(
                        node_id=out_nid,
                        index=len(g.node),
                        name=vi.name,
                        display_name=f"输出: {vi.name}",
                        op_type="GraphOutput",
                        zh_name="模型输出",
                        support_status="doc_only",
                        inputs=[vi.name],
                        is_io=True,
                        io_kind="output",
                        shape_label=shape_str(t_info.shape) if (t_info and t_info.shape) else "",
                    )
                )
            t_info = loaded.tensor_map.get(vi.name)
            edges_dto.append(
                GraphEdgeDTO(
                    id=f"e_out_{prod}_{vi.name}",
                    source=prod,
                    target=out_nid,
                    tensor_name=vi.name,
                    shape_label=shape_str(t_info.shape) if (t_info and t_info.shape) else "",
                    dtype=t_info.dtype if t_info else "",
                )
            )

    return GraphPayload(
        model_id=loaded.model_id,
        view_mode=view_mode,
        total_nodes=len(g.node),
        displayed_op_nodes=len(selected_set),
        constant_nodes=constant_nodes,
        rendered_nodes=len(nodes_dto),
        windowed=windowed,
        center_node_id=anchor if windowed else center_node_id,
        hops=hops,
        hide_constants=hide_constants,
        window_note_zh=window_note,
        output_to_node_id=output_to_node_id,
        nodes=nodes_dto,
        edges=edges_dto,
    )


def search_model_nodes(loaded: LoadedModel, query: str) -> list[NodeSearchHit]:
    q = (query or "").strip()
    if not q:
        return []
    q_low = q.lower()
    q_shape_norm = normalize_shape_text(q)
    looks_like_shape = bool(re.match(r"^[\[\(]?\s*[\da-z\?]+(\s*[,x×\*]\s*[\da-z\?]+)+\s*[\]\)]?$", q_low))

    hits: list[NodeSearchHit] = []
    for idx, node in enumerate(loaded.model_proto.graph.node):
        nid = f"node_{idx}"
        disp = _node_display_name(idx, node)
        matched_in = ""
        matched_text = ""

        if q_low in node.op_type.lower():
            matched_in = "op_type"
            matched_text = node.op_type
        elif node.name and q_low in node.name.lower():
            matched_in = "node_name"
            matched_text = node.name
        elif q_low in disp.lower():
            matched_in = "display_name"
            matched_text = disp
        else:
            meta = OPERATOR_ZH_METADATA.get(node.op_type, {})
            zh_name = str(meta.get("zh_name", ""))
            aliases = [str(a) for a in meta.get("aliases", [])]
            if zh_name and q_low in zh_name.lower():
                matched_in = "zh_name"
                matched_text = f"{node.op_type} ({zh_name})"
            else:
                alias_hit = next((a for a in aliases if q_low in a.lower()), None)
                if alias_hit:
                    matched_in = "alias"
                    matched_text = f"{node.op_type} ({alias_hit})"
        if not matched_in:
            # Search tensors (names, dtypes, normalized shapes)
            for tname in list(node.input) + list(node.output):
                if not tname:
                    continue
                if q_low in tname.lower():
                    matched_in = "tensor_name"
                    matched_text = tname
                    break
                ti = loaded.tensor_map.get(tname)
                if ti:
                    if q_low == ti.dtype.lower() or (len(q_low) >= 3 and q_low in ti.dtype.lower()):
                        matched_in = "dtype"
                        matched_text = f"{tname} ({ti.dtype})"
                        break
                    if ti.shape:
                        sn = _shape_to_norm(ti.shape)
                        if (looks_like_shape and q_shape_norm == sn) or (looks_like_shape and q_shape_norm in sn) or (q_shape_norm and "x" in q_shape_norm and q_shape_norm in sn):
                            matched_in = "shape"
                            matched_text = f"{tname} {shape_str(ti.shape)}"
                            break

        if matched_in:
            hits.append(
                NodeSearchHit(
                    node_id=nid,
                    index=idx,
                    name=node.name or "",
                    display_name=disp,
                    op_type=node.op_type,
                    matched_in=matched_in,
                    matched_text=matched_text,
                )
            )
    return hits


def _format_attr_value(val: Any) -> Any:
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    if isinstance(val, list):
        return [_format_attr_value(x) for x in val]
    if isinstance(val, onnx.TensorProto):
        return f"TensorProto({ONNX_ELEM_TYPE_TO_STR.get(val.data_type, '?')} {list(val.dims)})"
    if isinstance(val, onnx.GraphProto):
        return f"SubGraph({val.name}, {len(val.node)} nodes)"
    return val


def get_node_detail(loaded: LoadedModel, node_id: str) -> NodeDetailDTO | None:
    if not node_id.startswith("node_"):
        return None
    try:
        idx = int(node_id.split("_")[1])
    except Exception:
        return None
    g = loaded.model_proto.graph
    if idx < 0 or idx >= len(g.node):
        return None

    node = g.node[idx]
    dom = node.domain or ""
    opset = loaded.opset_imports.get(dom or "ai.onnx", loaded.default_opset)
    schema = get_schema_for_op(node.op_type, domain=dom, opset=opset)
    demo_ops = set(list_demo_op_types())
    status = "demo" if (node.op_type in demo_ops and dom in ("", "ai.onnx")) else ("custom" if dom not in ("", "ai.onnx", "ai.onnx.ml") else "doc_only")
    zh_name = OPERATOR_ZH_METADATA.get(node.op_type, {}).get("zh_name", node.op_type)

    inputs_info: list[TensorValueInfo] = []
    for pos, in_name in enumerate(node.input):
        if not in_name:
            formal_name = schema.inputs[pos].name if (schema and pos < len(schema.inputs)) else f"input_{pos}"
            inputs_info.append(TensorValueInfo(name=f"(未连接:{formal_name})", is_optional_missing=True))
        else:
            ti = loaded.tensor_map.get(in_name)
            inputs_info.append(ti if ti else TensorValueInfo(name=in_name))

    outputs_info: list[TensorValueInfo] = []
    for pos, out_name in enumerate(node.output):
        if not out_name:
            outputs_info.append(TensorValueInfo(name=f"(空输出_{pos})", is_optional_missing=True))
        else:
            ti = loaded.tensor_map.get(out_name)
            outputs_info.append(ti if ti else TensorValueInfo(name=out_name))

    # Attributes + schema defaults
    present_attrs: dict[str, ModelAttrInfo] = {}
    for a in node.attribute:
        try:
            val = _format_attr_value(helper.get_attribute_value(a))
        except Exception:
            val = str(a.type)
        a_type = str(onnx.AttributeProto.AttributeType.Name(a.type))
        present_attrs[a.name] = ModelAttrInfo(name=a.name, type=a_type, value=val, is_default=False)

    if schema:
        for attr_name, attr_def in schema.attributes.items():
            dv_str = None
            dv = getattr(attr_def, "default_value", None)
            if dv is not None and getattr(dv, "name", ""):
                try:
                    dv_str = _format_attr_value(helper.get_attribute_value(dv))
                except Exception:
                    dv_str = None
            if attr_name in present_attrs:
                present_attrs[attr_name].default_value = dv_str
            elif dv_str is not None:
                present_attrs[attr_name] = ModelAttrInfo(
                    name=attr_name,
                    type=str(attr_def.type).replace("AttrType.", ""),
                    value=dv_str,
                    default_value=dv_str,
                    is_default=True,
                )

    producer, consumers = _build_wiring(loaded)
    up_ids = []
    for in_name in node.input:
        if in_name and in_name in producer and producer[in_name] not in up_ids:
            up_ids.append(producer[in_name])
    down_ids = []
    for out_name in node.output:
        for c in consumers.get(out_name, []):
            if c not in down_ids:
                down_ids.append(c)

    warnings_zh: list[str] = []
    if status == "custom":
        warnings_zh.append(f"自定义域算子 ({dom}:{node.op_type})，本地标准 ONNX Schema 中未定义。")
    if any(i.shape_source == "unknown" for i in inputs_info + outputs_info if not i.is_optional_missing):
        warnings_zh.append("部分输入/输出 Shape 未知，可点击上方“静态形状推导”或指定输入尺寸。")

    param_count, weight_mem, act_mem, macs, flops = _compute_node_metrics(
        node, inputs_info, outputs_info, present_attrs
    )

    return NodeDetailDTO(
        model_id=loaded.model_id,
        node_id=node_id,
        index=idx,
        name=node.name or "",
        display_name=_node_display_name(idx, node),
        op_type=node.op_type,
        domain=dom,
        opset=opset,
        zh_name=zh_name,
        support_status=status,
        inputs=inputs_info,
        outputs=outputs_info,
        attributes=list(present_attrs.values()),
        upstream_node_ids=up_ids,
        downstream_node_ids=down_ids,
        param_count=param_count,
        weight_memory_bytes=weight_mem,
        activation_memory_bytes=act_mem,
        estimated_macs=macs,
        estimated_flops=flops,
        warnings_zh=warnings_zh,
    )


def _static_elem_count(shape: list[int | str]) -> int | None:
    if not shape:
        return None
    prod = 1
    for d in shape:
        if not isinstance(d, int) or d <= 0:
            return None
        prod *= d
    return prod


def _compute_node_metrics(
    node: onnx.NodeProto,
    inputs_info: list[TensorValueInfo],
    outputs_info: list[TensorValueInfo],
    attrs: dict[str, ModelAttrInfo],
) -> tuple[int, int, int | None, int | None, int | None]:
    """Compute exact parameter count, memory footprint, MACs, and FLOPs from real static shapes."""
    param_count = 0
    weight_mem = 0
    for inp in inputs_info:
        if inp.is_optional_missing or not inp.is_initializer:
            continue
        cnt = _static_elem_count(inp.shape)
        if cnt is not None:
            param_count += cnt
            weight_mem += cnt * DTYPE_BYTE_SIZE.get(inp.dtype, 4)

    act_mem: int | None = 0
    for out in outputs_info:
        if out.is_optional_missing:
            continue
        cnt = _static_elem_count(out.shape)
        if cnt is None:
            act_mem = None
            break
        act_mem = (act_mem or 0) + cnt * DTYPE_BYTE_SIZE.get(out.dtype, 4)

    macs: int | None = None
    flops: int | None = None
    op = node.op_type
    out0_elems = _static_elem_count(outputs_info[0].shape) if outputs_info and not outputs_info[0].is_optional_missing else None
    in0_elems = _static_elem_count(inputs_info[0].shape) if inputs_info and not inputs_info[0].is_optional_missing else None

    if op in ("Conv", "ConvTranspose") and len(inputs_info) >= 2 and out0_elems is not None and in0_elems is not None:
        w_shape = inputs_info[1].shape
        if len(w_shape) >= 3 and all(isinstance(d, int) and d > 0 for d in w_shape):
            kernel_elems = math.prod(int(d) for d in w_shape[2:])
            in_ch_per_group = int(w_shape[1])
            if op == "Conv":
                macs = out0_elems * in_ch_per_group * kernel_elems
            else:
                macs = in0_elems * in_ch_per_group * kernel_elems
            bias_ops = out0_elems if len(inputs_info) >= 3 and not inputs_info[2].is_optional_missing else 0
            flops = 2 * macs + bias_ops
    elif op == "MatMul" and len(inputs_info) >= 2 and out0_elems is not None:
        a_s = inputs_info[0].shape
        if len(a_s) >= 2 and isinstance(a_s[-1], int) and a_s[-1] > 0:
            macs = out0_elems * int(a_s[-1])
            flops = 2 * macs
    elif op == "Gemm" and len(inputs_info) >= 2 and out0_elems is not None:
        a_s = inputs_info[0].shape
        trans_a = int(attrs["transA"].value) if "transA" in attrs and isinstance(attrs["transA"].value, int) else 0
        if len(a_s) == 2:
            k_dim = a_s[0] if trans_a else a_s[1]
            if isinstance(k_dim, int) and k_dim > 0:
                macs = out0_elems * int(k_dim)
                bias_ops = out0_elems if len(inputs_info) >= 3 and not inputs_info[2].is_optional_missing else 0
                flops = 2 * macs + bias_ops
    elif op in ("AveragePool", "MaxPool") and out0_elems is not None:
        ks = attrs.get("kernel_shape")
        if ks and isinstance(ks.value, list) and all(isinstance(d, int) and d > 0 for d in ks.value):
            k_prod = math.prod(int(d) for d in ks.value)
            flops = out0_elems * k_prod
    elif op in ("BatchNormalization", "LayerNormalization", "InstanceNormalization", "GroupNormalization") and out0_elems is not None:
        macs = out0_elems
        flops = 2 * out0_elems
    elif op in ("Add", "Sub", "Mul", "Div", "Relu", "Sigmoid", "Exp", "Clip", "Tanh", "Softmax", "Silu") and out0_elems is not None:
        flops = out0_elems

    return param_count, weight_mem, act_mem, macs, flops


def get_tensor_detail(loaded: LoadedModel, tensor_name: str) -> TensorDetailDTO | None:
    """Return shape, element count, theoretical memory footprint, and producer/consumer links for a tensor."""
    if not tensor_name:
        return None
    ti = loaded.tensor_map.get(tensor_name)
    g = loaded.model_proto.graph
    producer, consumers = _build_wiring(loaded)
    prod_id = producer.get(tensor_name)
    prod_disp = ""
    if prod_id:
        if prod_id.startswith("__input__:"):
            prod_disp = f"模型输入: {tensor_name}"
        elif prod_id.startswith("node_"):
            idx = int(prod_id.split("_")[1])
            if 0 <= idx < len(g.node):
                prod_disp = f"{g.node[idx].op_type} ({_node_display_name(idx, g.node[idx])})"
    cons_ids = consumers.get(tensor_name, [])
    cons_disps: list[str] = []
    for cid in cons_ids:
        if cid.startswith("node_"):
            idx = int(cid.split("_")[1])
            if 0 <= idx < len(g.node):
                cons_disps.append(f"{g.node[idx].op_type} ({_node_display_name(idx, g.node[idx])})")

    if ti is None and prod_id is None and not cons_ids:
        return None

    shape = ti.shape if ti else []
    dtype = ti.dtype if ti else "UNKNOWN"
    elem_cnt = _static_elem_count(shape)
    mem_bytes = (elem_cnt * DTYPE_BYTE_SIZE.get(dtype, 4)) if elem_cnt is not None else None

    return TensorDetailDTO(
        model_id=loaded.model_id,
        name=tensor_name,
        shape=shape,
        dtype=dtype,
        shape_source=ti.shape_source if ti else "unknown",
        is_initializer=ti.is_initializer if ti else False,
        element_count=elem_cnt,
        memory_bytes=mem_bytes,
        producer_node_id=prod_id if (prod_id and prod_id.startswith("node_")) else None,
        producer_display=prod_disp,
        consumer_node_ids=cons_ids,
        consumer_displays=cons_disps,
        preview_values=ti.preview_values if ti else None,
    )


def _strip_tensor_proto(tp: onnx.TensorProto, max_inline_bytes: int = 4096) -> onnx.TensorProto:
    """Create a lightweight TensorProto copy preserving shape/dtype (and small constants <= 4 KB)."""
    out = onnx.TensorProto()
    out.name = tp.name
    out.data_type = tp.data_type
    out.dims.extend(tp.dims)
    out.data_location = TensorProto.DEFAULT

    dtype_name = ONNX_ELEM_TYPE_TO_STR.get(tp.data_type, "FLOAT")
    elem_bytes = DTYPE_BYTE_SIZE.get(dtype_name, 4)
    elem_cnt = 1
    for d in tp.dims:
        elem_cnt *= max(1, int(d))
    est_bytes = elem_cnt * elem_bytes

    if est_bytes <= max_inline_bytes and tp.data_location != TensorProto.EXTERNAL:
        if tp.raw_data:
            out.raw_data = tp.raw_data
        elif tp.float_data:
            out.float_data.extend(tp.float_data)
        elif tp.int32_data:
            out.int32_data.extend(tp.int32_data)
        elif tp.int64_data:
            out.int64_data.extend(tp.int64_data)
        elif tp.double_data:
            out.double_data.extend(tp.double_data)
        elif tp.uint64_data:
            out.uint64_data.extend(tp.uint64_data)
        elif tp.string_data:
            out.string_data.extend(tp.string_data)
    return out


def _make_vi_from_tensor_info(name: str, ti: TensorValueInfo | None) -> onnx.ValueInfoProto:
    vi = onnx.ValueInfoProto()
    vi.name = name
    tt = vi.type.tensor_type
    dtype_str = ti.dtype if ti else "FLOAT"
    tt.elem_type = STR_TO_ONNX_ELEM_TYPE.get(dtype_str, TensorProto.FLOAT)
    if ti and ti.shape:
        for d in ti.shape:
            dim = tt.shape.dim.add()
            if isinstance(d, int) and d > 0:
                dim.dim_value = d
            elif isinstance(d, str) and d and d != "?":
                dim.dim_param = d
    return vi


def export_onnx_for_netron(
    loaded: LoadedModel,
    view_mode: Literal["full", "neighborhood"] = "full",
    center_node_id: str | None = None,
    hops: int = 3,
    hide_constants: bool = False,
) -> bytes:
    """Export an in-memory lightweight ONNX ModelProto tailored for Netron Full Graph or Neighborhood rendering."""
    orig_model = loaded.model_proto
    orig_graph = orig_model.graph

    promoted_constants: dict[str, onnx.TensorProto] = {}
    selected_indices: list[int]

    if view_mode == "neighborhood":
        payload = build_graph_payload(
            loaded,
            center_node_id=center_node_id,
            hops=hops,
            hide_constants=hide_constants,
            view_mode="neighborhood",
        )
        sel_ids = {n.node_id for n in payload.nodes if not n.is_io}
        selected_indices = [i for i in range(len(orig_graph.node)) if f"node_{i}" in sel_ids]
    else:
        selected_indices = list(range(len(orig_graph.node)))

    nodes_out: list[onnx.NodeProto] = []
    used_tensors: set[str] = set()
    produced_by_selected: set[str] = set()
    consumed_by_selected: set[str] = set()

    for idx in selected_indices:
        n = orig_graph.node[idx]
        if hide_constants and n.op_type == "Constant":
            val_attr = next((a for a in n.attribute if a.name == "value" and a.HasField("t")), None)
            if val_attr is not None and n.output and n.output[0]:
                tp = _strip_tensor_proto(val_attr.t)
                tp.name = n.output[0]
                promoted_constants[tp.name] = tp
            continue
        nodes_out.append(n)
        for x in n.input:
            if x:
                used_tensors.add(x)
                consumed_by_selected.add(x)
        for x in n.output:
            if x:
                used_tensors.add(x)
                produced_by_selected.add(x)

    # Collect lightweight initializers
    inits_out: list[onnx.TensorProto] = []
    init_names_seen: set[str] = set()
    for init in orig_graph.initializer:
        if view_mode == "full" or init.name in used_tensors:
            inits_out.append(_strip_tensor_proto(init))
            init_names_seen.add(init.name)
    for cname, ctp in promoted_constants.items():
        if cname not in init_names_seen and (view_mode == "full" or cname in used_tensors):
            inits_out.append(ctp)
            init_names_seen.add(cname)

    # Build graph inputs & outputs
    inputs_out: list[onnx.ValueInfoProto] = []
    outputs_out: list[onnx.ValueInfoProto] = []
    if view_mode == "full":
        orig_in_names = {vi.name for vi in orig_graph.input}
        for vi in orig_graph.input:
            if vi.name not in init_names_seen:
                inputs_out.append(_make_vi_from_tensor_info(vi.name, loaded.tensor_map.get(vi.name)) if vi.name in loaded.tensor_map else vi)
        for vi in orig_graph.output:
            outputs_out.append(_make_vi_from_tensor_info(vi.name, loaded.tensor_map.get(vi.name)) if vi.name in loaded.tensor_map else vi)
        # Ensure promoted constant outputs don't masquerade as inputs
        _ = orig_in_names
    else:
        _, orig_consumers = _build_wiring(loaded)
        ext_inputs = sorted(t for t in consumed_by_selected if t not in produced_by_selected and t not in init_names_seen)
        orig_out_set = {vi.name for vi in orig_graph.output}
        ext_outputs = sorted(
            t
            for t in produced_by_selected
            if (t in orig_out_set) or any(f"node_{i}" not in {f"node_{j}" for j in selected_indices} for c in orig_consumers.get(t, []) if (i := int(c.split("_")[1])) >= 0)
        )
        for t in ext_inputs:
            inputs_out.append(_make_vi_from_tensor_info(t, loaded.tensor_map.get(t)))
        for t in ext_outputs:
            outputs_out.append(_make_vi_from_tensor_info(t, loaded.tensor_map.get(t)))

    # Value info for intermediate edges so Netron renders inferred Tensor Shapes cleanly
    io_names = {vi.name for vi in inputs_out} | {vi.name for vi in outputs_out} | init_names_seen
    vis_out: list[onnx.ValueInfoProto] = []
    for tname, ti in loaded.tensor_map.items():
        if tname in io_names or not ti.shape:
            continue
        if view_mode == "neighborhood" and tname not in used_tensors:
            continue
        vis_out.append(_make_vi_from_tensor_info(tname, ti))

    new_graph = helper.make_graph(
        nodes_out,
        orig_graph.name or "oxlab_graph",
        inputs_out,
        outputs_out,
        initializer=inits_out,
        value_info=vis_out,
    )
    new_model = helper.make_model(
        new_graph,
        ir_version=orig_model.ir_version or 8,
        opset_imports=list(orig_model.opset_import),
        producer_name=orig_model.producer_name or "ONNX Visual Lab",
        producer_version=orig_model.producer_version or "",
    )
    return new_model.SerializeToString()
