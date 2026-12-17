"""Offline bilingual internationalization (zh-CN / en) for backend API payloads."""

from __future__ import annotations

import re
from typing import Any

SUPPORTED_LANGS = ("zh-CN", "en")


def normalize_lang(lang: str | None) -> str:
    if not lang:
        return "zh-CN"
    low = lang.strip().lower()
    if low.startswith("en"):
        return "en"
    return "zh-CN"


CATEGORY_EN: dict[str, str] = {
    "全部": "All",
    "基础数学": "Basic Math",
    "激活": "Activation",
    "卷积与池化": "Conv & Pooling",
    "形状与重排": "Shape & Reorder",
    "矩阵": "Matrix",
    "索引与写入": "Indexing & Scatter",
    "归约": "Reduction",
    "归一化": "Normalization",
    "图像与采样": "Image & Sampling",
    "比较与逻辑": "Comparison & Logic",
    "类型与量化": "Type & Quantization",
    "形状计算": "Shape Ops",
    "控制流": "Control Flow",
    "Transformer 相关": "Transformer",
    "传统机器学习": "Traditional ML",
    "其他 ONNX 算子": "Other ONNX Ops",
}

ATTR_DESC_EN: dict[str, str] = {
    "blocksize": "Spatial upscaling / block factor; input channels C must be divisible by blocksize².",
    "mode": "Execution / interpolation / padding mode.",
    "perm": "Axis permutation order (0 .. rank-1 without duplicates).",
    "strides": "Sliding stride [stride_h, stride_w].",
    "pads": "Padding [pad_top, pad_left, pad_bottom, pad_right].",
    "dilations": "Kernel dilation [dil_h, dil_w].",
    "group": "Channel group count (1=standard, C_in=C_out=group for depthwise conv).",
    "auto_pad": "Automatic padding strategy (default NOTSET uses pads).",
    "output_padding": "Additional zero pixels appended to output bottom/right [op_h, op_w].",
    "axis": "Target dimension axis.",
    "axes": "List of target dimension axes.",
    "keepdims": "Whether to keep reduced dimensions of size 1 (1=keep, 0=squeeze).",
    "noop_with_empty_axes": "When axes is empty: 0=reduce all dims, 1=no-op passthrough.",
    "allowzero": "Opset 14+: 0=copy input dim when target has 0; 1=keep literal zero dim.",
    "to": "Target data type (e.g., FLOAT, FLOAT16, INT8, UINT8, INT32, INT64, BOOL).",
    "alpha": "Scaling / negative-slope coefficient alpha.",
    "beta": "Offset / bias / scale coefficient beta.",
    "gamma": "Scaling coefficient gamma.",
    "epsilon": "Small constant epsilon added to variance for numerical stability.",
    "num_groups": "Number of channel groups (must divide C).",
    "is_causal": "1=apply lower-triangular causal attention mask.",
    "scale": "Attention scaling factor (0 uses 1/sqrt(d_k)).",
    "interleaved": "RoPE pairing: 0=half-split (i, i+d/2); 1=interleaved even/odd (2i, 2i+1).",
    "rotary_embedding_dim": "Number of dimensions rotated (0 rotates full head_size).",
    "hidden_size": "Recurrent hidden state dimension H.",
    "linear_before_reset": "1=multiply R before applying reset gate r_t (PyTorch GRU style).",
    "coordinate_transformation_mode": "Coordinate mapping formula between output and input pixels.",
    "padding_mode": "Out-of-bounds sampling mode (zeros, border, reflection).",
    "align_corners": "1=align extrema -1/+1 with corner pixel centers.",
    "reduction": "Conflict reduction mode (none, add, mul, max, min, mean, sum).",
    "largest": "1=return largest K values, 0=smallest K values.",
    "sorted": "1=return elements in sorted order.",
    "kernel_shape": "Sliding window kernel size [Kh, Kw].",
    "p": "Lp norm order p.",
    "fmod": "0=floor mod, 1=C fmod (required for float inputs).",
    "direction": "Bitwise shift direction: LEFT or RIGHT.",
    "upper": "1=upper triangular, 0=lower triangular.",
    "k": "Diagonal offset k (0=main diagonal).",
    "equation": "Einstein summation subscript equation (e.g., ij,jk->ik).",
    "transA": "1=transpose matrix A before multiplication.",
    "transB": "1=transpose matrix B before multiplication.",
    "count_include_pad": "1=include padded zeros in averaging denominator.",
    "select_last_index": "On tied extrema: 0=first index, 1=last index.",
    "output_height": "Output ROI height.",
    "output_width": "Output ROI width.",
    "detect_positive": "1=detect +Inf.",
    "detect_negative": "1=detect -Inf.",
    "exclusive": "1=exclusive prefix scan (identity element at first position).",
    "reverse": "1=scan in reverse direction along axis.",
    "periodic": "1=periodic window (for FFT/STFT), 0=symmetric window.",
    "batch_dims": "Number of leading batch dimensions.",
    "batch_axis": "Batch dimension axis.",
    "time_axis": "Time step dimension axis.",
    "lambd": "Dead-zone threshold lambda.",
    "bias": "Additive bias / offset.",
    "value": "Scalar constant fill value.",
    "start": "Start dimension index.",
    "approximate": "Approximation mode: none (exact erf) or tanh.",
    "size": "Local response normalization window size.",
    "inverse": "1=compute inverse DFT (IDFT).",
}

OP_EN_META: dict[str, dict[str, str]] = {
    "DepthToSpace": {
        "summary": "Rearranges data from depth (channels) into blocks of spatial data (PixelShuffle) without weights.",
        "principle": (
            "DepthToSpace folds blocks of depth channels (size blocksize×blocksize) into spatial H×W dimensions.\n"
            "• DCR mode (ONNX default): input channels unfold as [blocksize, blocksize, C_out].\n"
            "• CRD mode (matches PyTorch PixelShuffle): input channels unfold as [C_out, blocksize, blocksize]."
        ),
        "deploy": "Edge NPU note (RK3588 / RK1820): Verify DCR vs CRD mode matches training export; non-aligned C2 channels may trigger NC1HWC2 repack workspace overhead.",
    },
    "SpaceToDepth": {
        "summary": "Splits spatial blocksize×blocksize patches into channel depth; exact inverse of DCR DepthToSpace.",
        "principle": "SpaceToDepth packs spatial blocks into channels losslessly (used in Focus / Reorg downsampling).",
        "deploy": "Edge NPU note: Some toolchains lower SpaceToDepth into Reshape + Transpose.",
    },
    "Reshape": {
        "summary": "Regroups tensor dimensions while preserving logical C-order linear sequence (supports -1 and 0).",
        "principle": (
            "Reshape keeps logical C-order element order unchanged and alters dimension strides.\n"
            "Important: Logical order invariance does NOT guarantee zero-copy on packed NPU layouts (e.g., NC1HWC2 / NCHW32c)!"
        ),
        "deploy": "Edge NPU note: Cross-channel/spatial Reshape on packed NCHW32c/NC1HWC2 buffers may require repacking.",
    },
    "Transpose": {
        "summary": "Permutes tensor axes according to perm, changing physical memory element order unlike Reshape.",
        "principle": "Transpose swaps axes per perm (output axis k reads input axis perm[k]), reordering elements in row-major memory.",
        "deploy": "Edge NPU note: Non-adjacent axis transposes break memory contiguity and may incur extra DMA copies or CPU fallback.",
    },
    "Conv": {
        "summary": "2D sliding convolution with W[C_out, C_in/group, K_h, K_w], strides, pads, dilations, and optional bias.",
        "principle": (
            "Conv slides receptive fields across spatial dimensions, multiplying and summing across C_in/group channels plus optional bias B.\n"
            "Note ONNX Conv weight axis order is [C_out, C_in/group, K_h, K_w] (opposite first two dims vs ConvTranspose)."
        ),
        "deploy": "Edge NPU note (RK3588 / RK1820): 1×1 and 3×3 stride=1/2 standard convolutions achieve peak NPU systolic array utilization.",
    },
    "ConvTranspose": {
        "summary": "Scatter-add upsampling convolution with W[C_in, C_out/group, K_h, K_w]; bias is added once per output cell.",
        "principle": (
            "ConvTranspose multiplies each input scalar by kernel W[ic, oc_local, :, :] and scatter-adds patches at stride offsets.\n"
            "Overlapping regions (stride < kernel) accumulate additively; Bias is applied once per output element after accumulation."
        ),
        "deploy": "Edge NPU note: May expand into zero-inserted conv; when kernel is divisible by stride, 1×1 Conv + DepthToSpace can avoid checkerboard artifacts.",
    },
    "Exp": {
        "summary": "Element-wise natural exponential y = e^x with synchronized function curve.",
        "principle": "Computes natural exponential e^x element-wise; compresses x < 0 into (0, 1) and grows rapidly for x > 0.",
        "deploy": "Edge NPU note (RK3588 / RK1820): Watch FP16 overflow for x > 11.09 and channel alignment (C2) bandwidth on 1-channel spatial maps.",
    },
    "Clip": {
        "summary": "Clamps tensor values element-wise into [min, max] (Opset 11+ uses optional scalar inputs).",
        "principle": "Limits every value to [min, max]. Since Opset 11, min and max are optional tensor inputs rather than attributes.",
        "deploy": "Edge NPU note: Clip(0, 6) (ReLU6) fuses cleanly into preceding Conv and helps bound INT8 activation dynamic range.",
    },
    "Cast": {
        "summary": "Direct C/IEEE numeric type cast (unlike affine QuantizeLinear with scale and zero_point).",
        "principle": (
            "Cast converts numeric representation directly (e.g., float→int truncates toward zero, FP32→FP16 rounds mantissa).\n"
            "Unlike QuantizeLinear, Cast has NO scale or zero_point so small fractions become 0 when cast to INT8."
        ),
        "deploy": "Edge NPU note: Never substitute Cast(FLOAT→INT8) for QuantizeLinear inside quantized feature pipelines.",
    },
    "MatMul": {
        "summary": "Matrix multiplication (2D or broadcasted batched >=3D) highlighting row × col dot products.",
        "principle": "Computes inner products between rows of A and columns of B with NumPy-style broadcasting on leading batch dims.",
        "deploy": "Edge NPU note: Aligning K and N dimensions to multiples of 16/32 improves hardware matrix-unit throughput.",
    },
    "Attention": {
        "summary": "Scaled dot-product multi-head attention: QK^T/√d_k (+ causal mask) → Softmax weights → weighted sum P·V.",
        "principle": "Computes scaled QK^T similarity scores, applies optional causal/padding mask and row-wise Softmax, then aggregates V.",
        "deploy": "Edge NPU note: Attention score matrix scales O(S²) with sequence length, dominating prefill memory bandwidth.",
    },
    "Softmax": {
        "summary": "Numerically stable axis-wise exponential normalization: max → exp(x - m) → sum → normalize.",
        "principle": "Subtracts group max m before exp to prevent overflow, then divides by group sum so probabilities sum to 1.",
        "deploy": "Edge NPU note: Non-trailing-axis Softmax may introduce extra Transpose repacking.",
    },
    "LSTM": {
        "summary": "Multi-timestep LSTM using ONNX [i, o, f, c] gate ordering, updating C_t and hidden state H_t.",
        "principle": "Iterates t=0..S-1 computing input, output, forget, and cell candidate gates (note ONNX [i,o,f,c] differs from PyTorch [i,f,g,o]).",
        "deploy": "Edge NPU note: Sequential time dependency limits parallelism; verify gate weight layout conversion on export.",
    },
    "GRU": {
        "summary": "Multi-timestep GRU using ONNX [z, r, h] gate ordering and optional linear_before_reset.",
        "principle": "Iterates t=0..S-1 updating reset gate r_t, update gate z_t, candidate state, and hidden state H_t.",
        "deploy": "Edge NPU note: Sequential time dependency; verify linear_before_reset matches framework export.",
    },
    "RNN": {
        "summary": "Multi-timestep vanilla RNN updating H_t = tanh(X_t W^T + H_{t-1} R^T + B).",
        "principle": "Iterates t=0..S-1 combining current input projection and previous hidden state projection.",
        "deploy": "Edge NPU note: Usually unrolled for short fixed sequence lengths on edge NPU.",
    },
}

_ERROR_ZH_TO_EN: list[tuple[str, str]] = [
    ("缺少输入张量", "Missing required input tensor"),
    ("元素总数不一致", "Element count mismatch"),
    ("广播不兼容", "Broadcast incompatible"),
    ("内维不匹配", "Inner dimension mismatch"),
    ("不能被", "is not divisible by"),
    ("整除", ""),
    ("越界", "out of bounds"),
    ("重复", "duplicate"),
    ("非法", "invalid"),
    ("大于上限", "exceeds upper bound"),
    ("必须为", "must be"),
    ("不支持", "unsupported"),
    ("无法解析", "Failed to parse ONNX file"),
    ("找不到模型文件", "Model file not found"),
]


def translate_error_message(msg: str, lang: str) -> str:
    if normalize_lang(lang) != "en" or not msg:
        return msg
    # Specific high-frequency patterns
    m = re.search(r"C=(\d+)\s*不能被\s*blocksize²=(\d+)\s*整除，请改为\s*(\d+)\s*或\s*(\d+)", msg)
    if m:
        return f"Invalid input: C={m.group(1)} is not divisible by blocksize²={m.group(2)}; please change C to {m.group(3)} or {m.group(4)}."
    m2 = re.search(r"K=(\d+).*?K=(\d+)", msg)
    if "内维不匹配" in msg and m2:
        return f"Inner dimension mismatch: A's last dim K={m2.group(1)} must equal B's second-to-last dim K={m2.group(2)}."
    if "形状元素总数不一致" in msg:
        nums = re.findall(r"\d+", msg)
        if len(nums) >= 2:
            return f"Element count mismatch: input has {nums[0]} elements, while target shape requires {nums[-1]} elements."
    if "最多只能出现一个 -1" in msg:
        return "Target shape may contain at most one -1 inferred dimension."
    if "重复轴索引" in msg:
        return "Duplicate axis index in perm; every axis 0..rank-1 must appear exactly once."
    if "长度" in msg and "perm" in msg:
        return "perm length must match input tensor rank."
    if "大于上限" in msg:
        return "Invalid Clip bounds: lower bound min is greater than upper bound max."
    if "广播不兼容" in msg:
        return f"Incompatible broadcast shapes ({msg}). Align dimensions from right to left so each pair is equal or 1."
    if "定义域" in msg:
        return "Input value out of mathematical domain for this operator."
    if "仅支持 .onnx" in msg:
        return "Only .onnx model files are supported."
    if "无法解析 ONNX" in msg:
        return "Failed to parse ONNX file (file may be corrupted or not a valid ONNX protobuf)."
    if "未找到 .onnx" in msg:
        return "No .onnx main model file found in uploaded files."

    # Generic fallback keeping numeric tokens readable
    out = msg
    for zh_k, en_v in _ERROR_ZH_TO_EN:
        out = out.replace(zh_k, en_v)
    return out


def localize_catalog_operator(op: dict[str, Any], lang: str) -> dict[str, Any]:
    if normalize_lang(lang) != "en":
        return op
    res = dict(op)
    op_type = res.get("op_type", "")
    en_meta = OP_EN_META.get(op_type, {})
    res["zh_name"] = op_type
    res["categories"] = [CATEGORY_EN.get(c, c) for c in res.get("categories", [])]
    if en_meta.get("summary"):
        res["summary_zh"] = en_meta["summary"]
    elif res.get("doc_summary"):
        first_line = str(res["doc_summary"]).strip().splitlines()[0][:180]
        res["summary_zh"] = first_line
    else:
        res["summary_zh"] = f"Standard ONNX operator {op_type}."
    return res


def localize_catalog_response(data: dict[str, Any], lang: str) -> dict[str, Any]:
    if normalize_lang(lang) != "en":
        return data
    out = dict(data)
    if "categories" in out:
        out["categories"] = [
            {**c, "name": CATEGORY_EN.get(c["name"], c["name"])}
            for c in out["categories"]
        ]
    if "operators" in out:
        out["operators"] = [localize_catalog_operator(o, lang) for o in out["operators"]]
    if "hits" in out:
        out["hits"] = [
            {**h, "operator": localize_catalog_operator(h["operator"], lang)}
            for h in out["hits"]
        ]
    return out


def localize_simulation(sim: dict[str, Any], lang: str) -> dict[str, Any]:
    if normalize_lang(lang) != "en":
        return sim
    res = dict(sim)
    op_type = res.get("op_type", "")
    en_meta = OP_EN_META.get(op_type, {})

    meta = dict(res.get("metadata") or {})
    meta["zh_name"] = op_type
    meta["categories"] = [CATEGORY_EN.get(c, c) for c in meta.get("categories", [])]
    if en_meta.get("summary"):
        meta["summary_zh"] = en_meta["summary"]
    else:
        meta["summary_zh"] = f"Interactive computation demo for ONNX {op_type}."

    attr_schemas = []
    for a in meta.get("attr_schemas", []):
        na = dict(a)
        na["description_zh"] = ATTR_DESC_EN.get(a.get("name", ""), f"Operator attribute {a.get('name', '')}.")
        attr_schemas.append(na)
    meta["attr_schemas"] = attr_schemas

    presets = []
    for p in meta.get("presets", []):
        np_item = dict(p)
        np_item["name_zh"] = p.get("id", "default").replace("_", " ").title()
        np_item["description_zh"] = f"Preset configuration: {p.get('id', 'default')}"
        presets.append(np_item)
    meta["presets"] = presets

    vh = dict(meta.get("view_hints") or {})
    if op_type == "Conv":
        vh["weight_layout_label"] = "Weight axis order: [C_out, C_in/group, K_h, K_w]"
    elif op_type == "ConvTranspose":
        vh["weight_layout_label"] = "ConvTranspose W layout: [C_in, C_out/group, K_h, K_w] (opposite first two dims vs Conv)"
    meta["view_hints"] = vh
    res["metadata"] = meta

    # Errors
    if res.get("errors"):
        res["errors"] = [
            {
                "field": e.get("field", ""),
                "message_zh": translate_error_message(e.get("message_zh", ""), "en"),
                "suggestion_zh": "Check input tensor shape, dtype, or operator attributes." if e.get("suggestion_zh") else "",
            }
            for e in res["errors"]
        ]

    # Inputs & Outputs descriptions
    res["inputs"] = [{**t, "description_zh": f"{t.get('role', 'input').title()} tensor {t.get('name')}"} for t in res.get("inputs", [])]
    res["outputs"] = [{**t, "description_zh": f"Output tensor {t.get('name')}"} for t in res.get("outputs", [])]

    # Shape info
    si = dict(res.get("shape_info") or {})
    if "output_shapes" in si:
        si["derivation_zh"] = f"Inputs {[t.get('shape') for t in res.get('inputs', [])]} → Output shapes {si['output_shapes']}"
    res["shape_info"] = si

    # Truncation note
    if res.get("truncated") and res.get("truncation_note_zh"):
        res["truncation_note_zh"] = f"Step count ({res.get('total_steps_estimated', len(res.get('steps', [])))}) exceeds display cap; showing initial steps while full output & trace remain exact."

    # Animation steps
    new_steps = []
    for st in res.get("steps", []):
        nst = dict(st)
        idx = st.get("index", 0)
        wr_desc = ", ".join(f"{w.get('tensor_id')}{w.get('coords')}={w.get('value')}" for w in st.get("writes", [])[:4])
        nst["title_zh"] = f"Step {idx + 1}: {op_type}" + (f" → {wr_desc}" if wr_desc else "")
        hl_desc = ", ".join(f"{h.get('tensor_id')}{h.get('coords')}={h.get('value')}" for h in st.get("highlights", [])[:4])
        nst["description_zh"] = (f"Read {hl_desc}. " if hl_desc else "") + (f"Write {wr_desc}." if wr_desc else "Compute intermediate state.")

        # Localize partial calc notes & labels
        new_pcs = []
        for pc in st.get("partial_calcs", []):
            npc = dict(pc)
            if npc.get("is_padding"):
                npc["note_zh"] = "Zero-padded border"
            elif npc.get("note_zh"):
                npc["note_zh"] = "Accumulated term"
            new_pcs.append(npc)
        nst["partial_calcs"] = new_pcs

        if nst.get("extra"):
            ex = dict(nst["extra"])
            if "bar_title" in ex:
                ex["bar_title"] = f"{op_type} Distribution"
            nst["extra"] = ex
        new_steps.append(nst)
    res["steps"] = new_steps

    # Trace map
    tm = dict(res.get("trace_map") or {})
    new_entries = {}
    for k, entry in (tm.get("entries") or {}).items():
        ne = dict(entry)
        ne["formula_zh"] = f"{ne.get('tensor_id')}{ne.get('coords')} = {ne.get('value')} (linear idx {ne.get('linear_index')})"
        new_entries[k] = ne
    res["trace_map"] = {"entries": new_entries}

    # Explain payload
    if res.get("explain"):
        ex = dict(res["explain"])
        ex["principle_zh"] = en_meta.get("principle") or f"{op_type} executes according to the standard ONNX specification."
        ex["shape_derivation_zh"] = f"Inputs {[t.get('shape') for t in res.get('inputs', [])]} → Outputs {[t.get('shape') for t in res.get('outputs', [])]}"
        ex["dtype_rules_zh"] = f"Input dtypes: {[t.get('dtype') for t in res.get('inputs', [])]} → Output dtypes: {[t.get('dtype') for t in res.get('outputs', [])]}"
        ex["deployment_notes_zh"] = en_meta.get("deploy") or "Edge deployment note (RK3588 / RK1820): Check tensor memory layout alignment, FP16 dynamic range, and operator fusion support."
        ps = dict(ex.get("param_stats") or {})
        ps["notes_zh"] = f"Inputs={ps.get('input_elements', 0)}, Weights={ps.get('trainable_params', 0)}, Outputs={ps.get('output_elements', 0)}, Est. MACs={ps.get('estimated_macs') or 0}."
        ex["param_stats"] = ps
        res["explain"] = ex

    # Extra intermediate labels
    extra = dict(res.get("extra") or {})
    if "curve_title" in extra:
        extra["curve_title"] = f"{op_type} Curve"
    if "intermediate_tensors" in extra:
        extra["intermediate_tensors"] = [
            {**it, "description_zh": f"Intermediate tensor {it.get('name')}"}
            for it in extra["intermediate_tensors"]
        ]
    if "reshape_comparison" in extra and isinstance(extra["reshape_comparison"], dict):
        rc = dict(extra["reshape_comparison"])
        rc["description_zh"] = "Reshape comparison (same output shape, highlighted cells differ)"
        extra["reshape_comparison"] = rc
    res["extra"] = extra
    return res


def localize_model_summary(summary: dict[str, Any], lang: str) -> dict[str, Any]:
    if normalize_lang(lang) != "en":
        return summary
    res = dict(summary)
    warns: list[str] = []
    if res.get("missing_external_files"):
        warns.append(f"Missing external weight files: {', '.join(res['missing_external_files'])}. Graph structure remains inspectable.")
    if res.get("has_dynamic_shapes"):
        warns.append("Model contains symbolic or unknown dynamic dimensions (preserved as-is; specify input dims to run static shape inference).")
    res["warnings_zh"] = warns
    return res


def localize_graph_payload(graph: dict[str, Any], lang: str) -> dict[str, Any]:
    if normalize_lang(lang) != "en":
        return graph
    res = dict(graph)
    raw_nodes = res.get("nodes", [])
    center_id = res.get("center_node_id")
    center_label = center_id or "focus"
    for n in raw_nodes:
        if center_id and n.get("node_id") == center_id:
            center_label = n.get("display_name") or n.get("name") or center_id
            break
    if res.get("view_mode") == "neighborhood" or res.get("windowed"):
        shown = res.get("displayed_op_nodes", res.get("rendered_nodes", 0))
        res["window_note_zh"] = (
            f"Neighborhood mode: ±{res.get('hops')} hops around {center_label} ({shown} / {res.get('total_nodes')} nodes)"
        )
    localized_nodes = []
    for n in raw_nodes:
        nn = dict(n)
        if nn.get("is_io"):
            if nn.get("io_kind") == "input":
                nn["zh_name"] = "Model Input"
                nn["display_name"] = f"Input: {nn.get('name', '')}"
            else:
                nn["zh_name"] = "Model Output"
                nn["display_name"] = f"Output: {nn.get('name', '')}"
        else:
            nn["zh_name"] = nn.get("op_type", "")
        localized_nodes.append(nn)
    res["nodes"] = localized_nodes
    return res


def localize_tensor_detail(detail: dict[str, Any], lang: str) -> dict[str, Any]:
    if normalize_lang(lang) != "en":
        return detail
    res = dict(detail)
    prod = res.get("producer_display", "")
    if prod.startswith("模型输入:"):
        res["producer_display"] = "Model Input: " + prod.split(":", 1)[1].strip()
    return res


def localize_node_detail(detail: dict[str, Any], lang: str) -> dict[str, Any]:
    if normalize_lang(lang) != "en":
        return detail
    res = dict(detail)
    res["zh_name"] = res.get("op_type", "")
    warns: list[str] = []
    if res.get("support_status") == "custom":
        warns.append(f"Custom domain operator ({res.get('domain')}:{res.get('op_type')}), not in standard ONNX schema.")
    if any(i.get("shape_source") == "unknown" for i in res.get("inputs", []) + res.get("outputs", []) if not i.get("is_optional_missing")):
        warns.append("Some input/output shapes are unknown; specify input dimensions and run static shape inference.")
    res["warnings_zh"] = warns
    return res


def localize_teaching_response(resp: dict[str, Any], lang: str) -> dict[str, Any]:
    if normalize_lang(lang) != "en":
        return resp
    res = dict(resp)
    res["node_detail"] = localize_node_detail(res["node_detail"], lang)
    t = dict(res["teaching"])
    op_type = res["node_detail"].get("op_type", "")
    if t.get("can_teach") and t.get("can_preserve_semantics"):
        t["reason_zh"] = f"Adapted {op_type} into a small interactive teaching example preserving core operator semantics."
    elif t.get("can_teach"):
        t["reason_zh"] = f"Fallback teaching example loaded for {op_type} (dynamic or non-standard shape)."
    else:
        t["reason_zh"] = f"Operator {op_type} currently has documentation-only schema inspection (no step-by-step animation yet)."
    t["substitutions"] = [
        {
            "item": s.get("item", "Tensor"),
            "original": s.get("original", ""),
            "adapted": s.get("adapted", ""),
            "reason_zh": "Downscaled for clear cell-by-cell inspection while preserving operator semantics.",
        }
        for s in t.get("substitutions", [])
    ]
    if t.get("simulation"):
        t["simulation"] = localize_simulation(t["simulation"], lang)
    res["teaching"] = t
    return res
