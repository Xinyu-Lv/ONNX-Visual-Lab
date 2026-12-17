"""2D Conv operator implementation with receptive field, padding, dilation, and group support."""

from __future__ import annotations

from typing import Any
import numpy as np

from ..core.registry import register_operator
from ..core.tensor_utils import (
    MAX_ANIMATION_STEPS,
    clean_scalar,
    compute_linear_index,
    ndarray_to_tensor_data,
    tensor_data_to_ndarray,
    trace_key,
)
from ..core.types import (
    AnimationStep,
    AttrSchema,
    ExplainPayload,
    FieldError,
    NodeDetailDTO,
    OperatorMetadata,
    ParamStats,
    PartialCalcItem,
    PresetInfo,
    StepHighlight,
    StepWrite,
    TeachingAdaptationDTO,
    TeachingSubstitution,
    TensorData,
    TraceEntry,
    TraceMap,
    TraceRef,
    ValidationResult,
)
from .base import BaseOperator


def _compute_effective_pads(
    h_in: int, w_in: int, kh: int, kw: int, strides: list[int], dilations: list[int], pads: list[int], auto_pad: str
) -> list[int]:
    if auto_pad == "NOTSET" or not auto_pad:
        return [int(p) for p in pads]
    if auto_pad == "VALID":
        return [0, 0, 0, 0]
    sh, sw = strides
    dh, dw = dilations
    eff_kh = dh * (kh - 1) + 1
    eff_kw = dw * (kw - 1) + 1
    h_out = (h_in + sh - 1) // sh
    w_out = (w_in + sw - 1) // sw
    pad_h = max(0, (h_out - 1) * sh + eff_kh - h_in)
    pad_w = max(0, (w_out - 1) * sw + eff_kw - w_in)
    if auto_pad == "SAME_LOWER":
        pt = (pad_h + 1) // 2
        pl = (pad_w + 1) // 2
    else:  # SAME_UPPER
        pt = pad_h // 2
        pl = pad_w // 2
    return [pt, pl, pad_h - pt, pad_w - pl]


@register_operator
class ConvOperator(BaseOperator):
    def metadata(self) -> OperatorMetadata:
        return OperatorMetadata(
            op_type="Conv",
            zh_name="二维卷积",
            aliases=["conv", "conv2d", "二维卷积", "深度卷积", "分组卷积", "1x1卷积", "dwconv"],
            categories=["卷积与池化"],
            summary_zh="使用权重核 W[C_out, C_in/group, K_h, K_w] 在输入特征图上滑动计算感受野乘加，支持多通道、偏置、步长、填充、膨胀和分组卷积。",
            support_status="demo",
            default_opset=19,
            min_opset=1,
            attr_schemas=[
                AttrSchema(name="strides", type="ints", default=[1, 1], description_zh="滑动步长 [stride_h, stride_w]。"),
                AttrSchema(name="pads", type="ints", default=[0, 0, 0, 0], description_zh="四边填充 [pad_top, pad_left, pad_bottom, pad_right]。"),
                AttrSchema(name="dilations", type="ints", default=[1, 1], description_zh="空洞/膨胀率 [dil_h, dil_w]。"),
                AttrSchema(name="group", type="int", default=1, min_value=1, description_zh="分组数：1 为普通卷积，group=C_in=C_out 时为深度可分离卷积 (DWConv)。"),
                AttrSchema(name="auto_pad", type="string", default="NOTSET", options=["NOTSET", "SAME_UPPER", "SAME_LOWER", "VALID"], description_zh="自动填充策略，默认 NOTSET（使用 pads）。"),
            ],
            presets=[
                PresetInfo(id="single_3x3", name_zh="单通道 3×3 卷积 [1,1,4,4]", description_zh="最清晰的单通道滑窗演示，逐步查看感受野、逐项乘积与求和。"),
                PresetInfo(id="multi_ch_3x3", name_zh="多通道融合+Bias [1,2,3,3]", description_zh="2 输入通道融合到 2 输出通道并叠加偏置 B。"),
                PresetInfo(id="pointwise_1x1", name_zh="1×1 点卷积 [1,3,2,2]", description_zh="展示通道跨维线性组合（无空间邻域混合）。"),
                PresetInfo(id="grouped_2", name_zh="分组卷积 group=2 [1,4,3,3]", description_zh="输入 4 通道分为 2 组，每组独立处理 2 个输入通道。"),
                PresetInfo(id="depthwise_2", name_zh="深度卷积 DWConv [1,2,3,3]", description_zh="group=C_in=C_out=2，每个通道拥有独立卷积核，互不融合。"),
                PresetInfo(id="stride_pad_dil", name_zh="步长+填充+膨胀 [1,1,4,4]", description_zh="stride=[2,2], pads=[1,1,1,1], dilations=[2,2]，高亮 Padding 0 格。"),
            ],
            supports_bias=True,
            view_hints={"primary_view": "conv_sliding", "weight_layout_label": "W 轴顺序: [C_out, C_in/group, K_h, K_w]"},
        )

    def default_inputs(self, preset_id: str | None = None) -> tuple[list[TensorData], dict[str, Any], int]:
        if preset_id == "multi_ch_3x3":
            x = np.arange(1, 19, dtype=np.float32).reshape(1, 2, 3, 3)
            w = np.array(
                [
                    [[[1, 0, -1], [1, 0, -1], [1, 0, -1]], [[0, 1, 0], [0, 1, 0], [0, 1, 0]]],
                    [[[1, 1, 1], [0, 0, 0], [-1, -1, -1]], [[1, 0, 0], [0, 1, 0], [0, 0, 1]]],
                ],
                dtype=np.float32,
            )
            b = np.array([1.0, -2.0], dtype=np.float32)
            return (
                [
                    ndarray_to_tensor_data("X", x, "FLOAT", "input", "输入特征图 [1,2,3,3]"),
                    ndarray_to_tensor_data("W", w, "FLOAT", "weight", "卷积核 [C_out=2, C_in=2, 3, 3]"),
                    ndarray_to_tensor_data("B", b, "FLOAT", "bias", "偏置向量 [C_out=2]"),
                ],
                {"strides": [1, 1], "pads": [0, 0, 0, 0], "dilations": [1, 1], "group": 1, "auto_pad": "NOTSET"},
                19,
            )
        if preset_id == "pointwise_1x1":
            x = np.arange(1, 13, dtype=np.float32).reshape(1, 3, 2, 2)
            w = np.array([[[[1]], [[2]], [[-1]]], [[[0]], [[1]], [[1]]]], dtype=np.float32)
            b = np.array([0.5, -1.0], dtype=np.float32)
            return (
                [
                    ndarray_to_tensor_data("X", x, "FLOAT", "input", "输入特征图 [1,3,2,2]"),
                    ndarray_to_tensor_data("W", w, "FLOAT", "weight", "1×1 卷积核 [2,3,1,1]"),
                    ndarray_to_tensor_data("B", b, "FLOAT", "bias", "偏置 [2]"),
                ],
                {"strides": [1, 1], "pads": [0, 0, 0, 0], "dilations": [1, 1], "group": 1, "auto_pad": "NOTSET"},
                19,
            )
        if preset_id == "grouped_2":
            x = np.arange(1, 37, dtype=np.float32).reshape(1, 4, 3, 3)
            w = np.ones((2, 2, 3, 3), dtype=np.float32)
            w[1] = -1.0
            return (
                [
                    ndarray_to_tensor_data("X", x, "FLOAT", "input", "输入特征图 [1,4,3,3]"),
                    ndarray_to_tensor_data("W", w, "FLOAT", "weight", "分组卷积核 [C_out=2, C_in/2=2, 3, 3]"),
                ],
                {"strides": [1, 1], "pads": [0, 0, 0, 0], "dilations": [1, 1], "group": 2, "auto_pad": "NOTSET"},
                19,
            )
        if preset_id == "depthwise_2":
            x = np.arange(1, 19, dtype=np.float32).reshape(1, 2, 3, 3)
            w = np.array([[[[1, 0, 0], [0, 1, 0], [0, 0, 1]]], [[[0, 1, 0], [1, 1, 1], [0, 1, 0]]]], dtype=np.float32)
            return (
                [
                    ndarray_to_tensor_data("X", x, "FLOAT", "input", "输入特征图 [1,2,3,3]"),
                    ndarray_to_tensor_data("W", w, "FLOAT", "weight", "DWConv 核 [C_out=2, 1, 3, 3]"),
                ],
                {"strides": [1, 1], "pads": [0, 0, 0, 0], "dilations": [1, 1], "group": 2, "auto_pad": "NOTSET"},
                19,
            )
        if preset_id == "stride_pad_dil":
            x = np.arange(1, 17, dtype=np.float32).reshape(1, 1, 4, 4)
            w = np.array([[[[1, 2], [3, 4]]]], dtype=np.float32)
            return (
                [
                    ndarray_to_tensor_data("X", x, "FLOAT", "input", "输入特征图 [1,1,4,4]"),
                    ndarray_to_tensor_data("W", w, "FLOAT", "weight", "卷积核 [1,1,2,2]"),
                ],
                {"strides": [2, 2], "pads": [1, 1, 1, 1], "dilations": [2, 2], "group": 1, "auto_pad": "NOTSET"},
                19,
            )

        # Default: single_3x3
        x = np.arange(1, 17, dtype=np.float32).reshape(1, 1, 4, 4)
        w = np.array([[[[1, 0, -1], [1, 0, -1], [1, 0, -1]]]], dtype=np.float32)
        return (
            [
                ndarray_to_tensor_data("X", x, "FLOAT", "input", "输入特征图 [1,1,4,4]"),
                ndarray_to_tensor_data("W", w, "FLOAT", "weight", "3×3 卷积核 [C_out=1, C_in=1, 3, 3]"),
            ],
            {"strides": [1, 1], "pads": [0, 0, 0, 0], "dilations": [1, 1], "group": 1, "auto_pad": "NOTSET"},
            19,
        )

    def validate(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ValidationResult:
        errors: list[FieldError] = []
        if len(inputs) < 2:
            errors.append(FieldError(field="inputs", message_zh="Conv 至少需要输入 X 和卷积核 W。"))
            return ValidationResult(valid=False, errors=errors)

        x, w = inputs[0], inputs[1]
        if len(x.shape) != 4:
            errors.append(FieldError(field="inputs.X.shape", message_zh=f"当前教学 Conv 支持 4D [N, C_in, H, W]，输入 X 为 {x.shape}。"))
        if len(w.shape) != 4:
            errors.append(FieldError(field="inputs.W.shape", message_zh=f"卷积核 W 必须为 4D [C_out, C_in/group, K_h, K_w]，当前为 {w.shape}。"))

        group = int(attrs.get("group", 1))
        if group < 1:
            errors.append(FieldError(field="attrs.group", message_zh=f"group={group} 非法，必须 >= 1。"))

        strides = attrs.get("strides", [1, 1])
        dilations = attrs.get("dilations", [1, 1])
        pads = attrs.get("pads", [0, 0, 0, 0])
        auto_pad = str(attrs.get("auto_pad", "NOTSET"))

        if len(strides) != 2 or any(int(s) < 1 for s in strides):
            errors.append(FieldError(field="attrs.strides", message_zh=f"strides={strides} 非法，必须为 2 个正整数。"))
        if len(dilations) != 2 or any(int(d) < 1 for d in dilations):
            errors.append(FieldError(field="attrs.dilations", message_zh=f"dilations={dilations} 非法，必须为 2 个正整数。"))
        if len(pads) != 4 or any(int(p) < 0 for p in pads):
            errors.append(FieldError(field="attrs.pads", message_zh=f"pads={pads} 非法，必须为 4 个非负整数 [top, left, bottom, right]。"))

        if len(x.shape) == 4 and len(w.shape) == 4 and group >= 1:
            _, c_in, h_in, w_in = x.shape
            c_out, c_per_g, kh, kw = w.shape
            if c_in % group != 0:
                errors.append(FieldError(field="attrs.group", message_zh=f"输入通道 C_in={c_in} 不能被 group={group} 整除。"))
            if c_out % group != 0:
                errors.append(FieldError(field="attrs.group", message_zh=f"输出通道 C_out={c_out} 不能被 group={group} 整除。"))
            if c_in % group == 0 and c_per_g != c_in // group:
                errors.append(
                    FieldError(
                        field="inputs.W.shape",
                        message_zh=f"权重第 1 维 C_in/group={c_per_g} 与 X 的 C_in/group={c_in // group} 不匹配。",
                        suggestion_zh=f"请将 W 形状第 1 维改为 {c_in // group}，或调整 group。",
                    )
                )
            if len(inputs) >= 3 and inputs[2] is not None:
                b = inputs[2]
                if len(b.shape) != 1 or b.shape[0] != c_out:
                    errors.append(FieldError(field="inputs.B.shape", message_zh=f"偏置 B 必须是一维且长度为 C_out={c_out}，当前为 {b.shape}。"))

            if len(strides) == 2 and len(dilations) == 2 and len(pads) == 4 and all(s >= 1 for s in strides) and all(d >= 1 for d in dilations):
                eff_pads = _compute_effective_pads(h_in, w_in, kh, kw, [int(s) for s in strides], [int(d) for d in dilations], [int(p) for p in pads], auto_pad)
                eff_kh = int(dilations[0]) * (kh - 1) + 1
                eff_kw = int(dilations[1]) * (kw - 1) + 1
                if h_in + eff_pads[0] + eff_pads[2] < eff_kh or w_in + eff_pads[1] + eff_pads[3] < eff_kw:
                    errors.append(
                        FieldError(
                            field="inputs.W.shape",
                            message_zh=f"填充后输入尺寸 [{h_in + eff_pads[0] + eff_pads[2]}, {w_in + eff_pads[1] + eff_pads[3]}] 小于有效卷积核 [{eff_kh}, {eff_kw}]，输出尺寸为负。",
                            suggestion_zh="增大输入空间尺寸、减小卷积核或增加 pads。",
                        )
                    )

        return ValidationResult(valid=len(errors) == 0, errors=errors)

    def infer_shape(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> dict[str, Any]:
        n, _, h_in, w_in = inputs[0].shape
        c_out, _, kh, kw = inputs[1].shape
        strides = [int(s) for s in attrs.get("strides", [1, 1])]
        dilations = [int(d) for d in attrs.get("dilations", [1, 1])]
        pads = [int(p) for p in attrs.get("pads", [0, 0, 0, 0])]
        auto_pad = str(attrs.get("auto_pad", "NOTSET"))
        eff_pads = _compute_effective_pads(h_in, w_in, kh, kw, strides, dilations, pads, auto_pad)
        eff_kh = dilations[0] * (kh - 1) + 1
        eff_kw = dilations[1] * (kw - 1) + 1
        h_out = (h_in + eff_pads[0] + eff_pads[2] - eff_kh) // strides[0] + 1
        w_out = (w_in + eff_pads[1] + eff_pads[3] - eff_kw) // strides[1] + 1
        return {
            "output_shapes": [[n, c_out, h_out, w_out]],
            "effective_pads": eff_pads,
            "derivation_zh": (
                f"有效核尺寸=[{eff_kh},{eff_kw}]，实际 pads={eff_pads}，strides={strides} → "
                f"H_out=floor(({h_in}+{eff_pads[0]}+{eff_pads[2]}-{eff_kh})/{strides[0]})+1={h_out}，"
                f"W_out=floor(({w_in}+{eff_pads[1]}+{eff_pads[3]}-{eff_kw})/{strides[1]})+1={w_out}。"
            ),
        }

    def compute(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> list[TensorData]:
        x_arr = tensor_data_to_ndarray(inputs[0]).astype(np.float64)
        w_arr = tensor_data_to_ndarray(inputs[1]).astype(np.float64)
        b_arr = tensor_data_to_ndarray(inputs[2]).astype(np.float64) if len(inputs) >= 3 and inputs[2] is not None else None

        n, c_in, h_in, w_in = x_arr.shape
        c_out, c_per_g, kh, kw = w_arr.shape
        strides = [int(s) for s in attrs.get("strides", [1, 1])]
        dilations = [int(d) for d in attrs.get("dilations", [1, 1])]
        pads = [int(p) for p in attrs.get("pads", [0, 0, 0, 0])]
        group = int(attrs.get("group", 1))
        auto_pad = str(attrs.get("auto_pad", "NOTSET"))
        eff_pads = _compute_effective_pads(h_in, w_in, kh, kw, strides, dilations, pads, auto_pad)

        eff_kh = dilations[0] * (kh - 1) + 1
        eff_kw = dilations[1] * (kw - 1) + 1
        h_out = (h_in + eff_pads[0] + eff_pads[2] - eff_kh) // strides[0] + 1
        w_out = (w_in + eff_pads[1] + eff_pads[3] - eff_kw) // strides[1] + 1
        out = np.zeros((n, c_out, h_out, w_out), dtype=np.float64)

        oc_per_g = c_out // group
        for ni in range(n):
            for oc in range(c_out):
                g = oc // oc_per_g
                ic_base = g * c_per_g
                for ho in range(h_out):
                    for wo in range(w_out):
                        acc = 0.0
                        for ic_loc in range(c_per_g):
                            ic = ic_base + ic_loc
                            for k_h in range(kh):
                                hi = ho * strides[0] - eff_pads[0] + k_h * dilations[0]
                                if hi < 0 or hi >= h_in:
                                    continue
                                for k_w in range(kw):
                                    wi = wo * strides[1] - eff_pads[1] + k_w * dilations[1]
                                    if wi < 0 or wi >= w_in:
                                        continue
                                    acc += x_arr[ni, ic, hi, wi] * w_arr[oc, ic_loc, k_h, k_w]
                        if b_arr is not None:
                            acc += b_arr[oc]
                        out[ni, oc, ho, wo] = acc

        return [ndarray_to_tensor_data("Y", out, inputs[0].dtype, "output", "卷积输出特征图")]

    def generate_steps(
        self,
        inputs: list[TensorData],
        outputs: list[TensorData],
        attrs: dict[str, Any],
        opset: int,
    ) -> tuple[list[AnimationStep], TraceMap, bool, str, dict[str, Any]]:
        x_td, w_td, y_td = inputs[0], inputs[1], outputs[0]
        b_td = inputs[2] if len(inputs) >= 3 and inputs[2] is not None else None
        x_arr = tensor_data_to_ndarray(x_td)
        w_arr = tensor_data_to_ndarray(w_td)
        b_arr = tensor_data_to_ndarray(b_td) if b_td is not None else None
        y_arr = tensor_data_to_ndarray(y_td)

        n, c_in, h_in, w_in = x_arr.shape
        c_out, c_per_g, kh, kw = w_arr.shape
        _, _, h_out, w_out = y_arr.shape
        strides = [int(s) for s in attrs.get("strides", [1, 1])]
        dilations = [int(d) for d in attrs.get("dilations", [1, 1])]
        pads = [int(p) for p in attrs.get("pads", [0, 0, 0, 0])]
        group = int(attrs.get("group", 1))
        auto_pad = str(attrs.get("auto_pad", "NOTSET"))
        eff_pads = _compute_effective_pads(h_in, w_in, kh, kw, strides, dilations, pads, auto_pad)
        oc_per_g = c_out // group

        trace_entries: dict[str, TraceEntry] = {}
        steps: list[AnimationStep] = []
        total_est = n * c_out * h_out * w_out
        truncated = False
        trunc_note = ""

        # Initialize input targets collection
        in_targets: dict[str, list[TraceRef]] = {}

        for ni in range(n):
            for oc in range(c_out):
                g = oc // oc_per_g
                ic_base = g * c_per_g
                for ho in range(h_out):
                    for wo in range(w_out):
                        out_c = [ni, oc, ho, wo]
                        out_lin = compute_linear_index(out_c, y_td.shape)
                        out_val = clean_scalar(y_arr[ni, oc, ho, wo], y_td.dtype)
                        out_k = trace_key("Y", out_c)

                        sources: list[TraceRef] = []
                        highlights: list[StepHighlight] = []
                        partials: list[PartialCalcItem] = []
                        running = 0.0
                        term_idx = 0

                        for ic_loc in range(c_per_g):
                            ic = ic_base + ic_loc
                            for k_h in range(kh):
                                hi = ho * strides[0] - eff_pads[0] + k_h * dilations[0]
                                for k_w in range(kw):
                                    wi = wo * strides[1] - eff_pads[1] + k_w * dilations[1]
                                    w_c = [oc, ic_loc, k_h, k_w]
                                    w_val = clean_scalar(w_arr[oc, ic_loc, k_h, k_w], w_td.dtype)
                                    is_pad = hi < 0 or hi >= h_in or wi < 0 or wi >= w_in
                                    gid = f"g{ic_loc % 4}"
                                    if is_pad:
                                        x_val = 0
                                        prod = 0.0
                                        partials.append(
                                            PartialCalcItem(
                                                label=f"pad(C{ic},k{k_h},{k_w})",
                                                input_coords=[ni, ic, hi, wi],
                                                input_val=0,
                                                weight_coords=w_c,
                                                weight_val=w_val,
                                                product=0,
                                                running_sum=clean_scalar(running, y_td.dtype),
                                                is_padding=True,
                                                note_zh=f"越界填充位置 ({hi},{wi}) 取 0",
                                            )
                                        )
                                        highlights.append(StepHighlight(tensor_id="W", coords=w_c, linear_index=compute_linear_index(w_c, w_td.shape), role="weight", group_id=gid, label=f"w{term_idx}", value=w_val))
                                    else:
                                        in_c = [ni, ic, hi, wi]
                                        in_lin = compute_linear_index(in_c, x_td.shape)
                                        x_val = clean_scalar(x_arr[ni, ic, hi, wi], x_td.dtype)
                                        prod = float(x_val) * float(w_val)
                                        running += prod
                                        sources.append(TraceRef(tensor_id="X", coords=in_c, linear_index=in_lin, value=x_val, role="input", note_zh=f"× W{w_c}={w_val}"))
                                        in_k = trace_key("X", in_c)
                                        in_targets.setdefault(in_k, []).append(
                                            TraceRef(tensor_id="Y", coords=out_c, linear_index=out_lin, value=out_val, role="output", note_zh=f"经 W{w_c}={w_val}")
                                        )
                                        highlights.append(StepHighlight(tensor_id="X", coords=in_c, linear_index=in_lin, role="input", group_id=gid, label=f"C{ic}", value=x_val))
                                        highlights.append(StepHighlight(tensor_id="W", coords=w_c, linear_index=compute_linear_index(w_c, w_td.shape), role="weight", group_id=gid, label=f"w", value=w_val))
                                        partials.append(
                                            PartialCalcItem(
                                                label=f"C{ic}({hi},{wi})×W({k_h},{k_w})",
                                                input_coords=in_c,
                                                input_val=x_val,
                                                weight_coords=w_c,
                                                weight_val=w_val,
                                                product=clean_scalar(prod, y_td.dtype),
                                                running_sum=clean_scalar(running, y_td.dtype),
                                                is_padding=False,
                                            )
                                        )
                                    term_idx += 1

                        if b_arr is not None:
                            b_val = clean_scalar(b_arr[oc], b_td.dtype)
                            running += float(b_val)
                            highlights.append(StepHighlight(tensor_id="B", coords=[oc], linear_index=oc, role="bias", group_id="bias", label="Bias", value=b_val))
                            sources.append(TraceRef(tensor_id="B", coords=[oc], linear_index=oc, value=b_val, role="bias", note_zh="输出通道偏置"))
                            partials.append(
                                PartialCalcItem(
                                    label=f"+ Bias[{oc}]",
                                    weight_coords=[oc],
                                    weight_val=b_val,
                                    product=b_val,
                                    running_sum=clean_scalar(running, y_td.dtype),
                                    note_zh="加通道偏置",
                                )
                            )

                        trace_entries[out_k] = TraceEntry(
                            key=out_k,
                            tensor_id="Y",
                            coords=out_c,
                            linear_index=out_lin,
                            value=out_val,
                            sources=sources,
                            formula_zh=f"Y[{ni},{oc},{ho},{wo}] = 组 g={g} 通道 [{ic_base}..{ic_base+c_per_g-1}] 感受野内积" + (" + Bias" if b_arr is not None else "") + f" = {out_val}",
                        )

                        if len(steps) < MAX_ANIMATION_STEPS:
                            highlights.append(StepHighlight(tensor_id="Y", coords=out_c, linear_index=out_lin, role="output", group_id="out", label="输出", value=out_val))
                            steps.append(
                                AnimationStep(
                                    index=len(steps),
                                    title_zh=f"计算输出 Y[{ni},{oc},{ho},{wo}] = {out_val} (组 g={g})",
                                    description_zh=(
                                        f"输出通道 C{oc}（属于第 {g} 组，输入通道 {ic_base}~{ic_base+c_per_g-1}）在 ({ho},{wo}) 位置对 {kh}×{kw} 感受野乘加"
                                        + (f" 并加偏置 B[{oc}]={clean_scalar(b_arr[oc], b_td.dtype)}" if b_arr is not None else "")
                                        + f"，结果={out_val}。"
                                    ),
                                    formula_latex=rf"Y[{ni},{oc},{ho},{wo}] = \sum_{{c={ic_base}}}^{{{ic_base+c_per_g-1}}}\sum_{{k_h,k_w}} X \cdot W + {('B['+str(oc)+']') if b_arr is not None else '0'} = {out_val}",
                                    highlights=highlights,
                                    writes=[StepWrite(tensor_id="Y", coords=out_c, linear_index=out_lin, value=out_val, mode="set", group_id="out", label="输出")],
                                    partial_calcs=partials[:64],
                                )
                            )
                        else:
                            truncated = True

        for in_k, refs in in_targets.items():
            coords = [int(c) for c in in_k.split(":")[1].split(",")]
            val = clean_scalar(x_arr[tuple(coords)], x_td.dtype)
            trace_entries[in_k] = TraceEntry(
                key=in_k,
                tensor_id="X",
                coords=coords,
                linear_index=compute_linear_index(coords, x_td.shape),
                value=val,
                targets=refs,
                formula_zh=f"X{coords}={val} 参与了 {len(refs)} 个输出格子的感受野计算。",
            )

        if truncated:
            trunc_note = f"总输出格子数 {total_est} 超过上限 {MAX_ANIMATION_STEPS}，已截取前 {MAX_ANIMATION_STEPS} 步动画。"

        extra = {
            "total_steps_estimated": total_est,
            "weight_layout": "W: [C_out, C_in / group, K_h, K_w]",
            "effective_pads": eff_pads,
        }
        return steps, TraceMap(entries=trace_entries), truncated, trunc_note, extra

    def explain(self, inputs: list[TensorData], outputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ExplainPayload:
        x_td, w_td, y_td = inputs[0], inputs[1], outputs[0]
        b_td = inputs[2] if len(inputs) >= 3 else None
        n, c_in, h_in, w_in = x_td.shape
        c_out, c_per_g, kh, kw = w_td.shape
        _, _, h_out, w_out = y_td.shape
        strides = attrs.get("strides", [1, 1])
        pads = attrs.get("pads", [0, 0, 0, 0])
        dilations = attrs.get("dilations", [1, 1])
        group = int(attrs.get("group", 1))
        macs = n * c_out * h_out * w_out * c_per_g * kh * kw
        return ExplainPayload(
            principle_zh=(
                "二维卷积（Conv）在输入特征图上按 strides 滑动卷积核窗口（受 dilations 空洞率间隔采样、pads 补零影响），"
                "对同组内的 C_in/group 个输入通道和 K_h×K_w 窗口执行逐点乘加融合，若提供 B 则再加通道偏置。\n"
                "注意 ONNX Conv 权重轴顺序为 [C_out, C_in/group, K_h, K_w]，与 ConvTranspose 的 [C_in, C_out/group, K_h, K_w] 恰好前两维互换！"
            ),
            formulas_latex=[
                r"Y[n, c_o, h_o, w_o] = B[c_o] + \sum_{c=0}^{C_{in}/g - 1} \sum_{k_h=0}^{K_h-1} \sum_{k_w=0}^{K_w-1} X[n, g\cdot\frac{C_{in}}{g}+c,\; h_o s_h - p_t + k_h d_h,\; w_o s_w - p_l + k_w d_w] \cdot W[c_o, c, k_h, k_w]"
            ],
            shape_derivation_zh=f"X {x_td.shape}, W {w_td.shape}, strides={strides}, pads={pads}, dilations={dilations}, group={group} → Y {y_td.shape}",
            dtype_rules_zh=f"输入、权重与输出通常同为 {x_td.dtype}（量化场景下请查看 QLinearConv）。",
            param_stats=ParamStats(
                input_elements=x_td.size,
                weight_elements=w_td.size,
                bias_elements=b_td.size if b_td else 0,
                output_elements=y_td.size,
                trainable_params=w_td.size + (b_td.size if b_td else 0),
                estimated_macs=macs,
                notes_zh=f"理论乘加次数 MACs = N×C_out×H_out×W_out×(C_in/group)×K_h×K_w = {macs}。",
            ),
            code_numpy=(
                "# 参考 PyTorch / ONNX Runtime 标准实现，或使用 im2col + GEMM 展开"
            ),
            code_pytorch=(
                f"import torch.nn.functional as F\n"
                f"y = F.conv2d(x, w, bias=b, stride={strides}, padding=({pads[0]}, {pads[1]}), dilation={dilations}, groups={group})"
            ),
            code_cpp=(
                f"// NCHW 直接卷积（忽略边界越界即零填充）\n"
                f"// W 维度顺序: [C_out, C_in/group, Kh, Kw]"
            ),
            onnx_doc_url="https://onnx.ai/onnx/operators/onnx__Conv.html",
            deployment_notes_zh=(
                "端侧部署提示（RK3588 / RK1820）：\n"
                "1. 1×1 和 3×3 stride=1/2 普通卷积是 NPU 硬件阵列利用率最高的算子。\n"
                "2. Depthwise 卷积 (group=C_in) 计算密度低、访存占比高；带较大 dilation 或非对称 pads 可能影响硬件对齐效率。"
            ),
        )

    def adapt_from_node(self, node_detail: NodeDetailDTO) -> TeachingAdaptationDTO:
        attrs: dict[str, Any] = {"strides": [1, 1], "pads": [0, 0, 0, 0], "dilations": [1, 1], "group": 1, "auto_pad": "NOTSET"}
        for a in node_detail.attributes:
            if a.name in attrs and a.value is not None:
                attrs[a.name] = a.value

        orig_x = node_detail.inputs[0].shape if len(node_detail.inputs) >= 1 else []
        orig_w = node_detail.inputs[1].shape if len(node_detail.inputs) >= 2 else []
        if len(orig_w) != 4 or not all(isinstance(d, int) and d > 0 for d in orig_w):
            sim = self.simulate(opset=node_detail.opset)
            return TeachingAdaptationDTO(
                can_teach=True,
                can_preserve_semantics=False,
                reason_zh="真实 Conv 权重维度含动态/未知值或非 4D（如 1D/3D 卷积），已回退为标准 2D 3×3 卷积教学实例。",
                downscaled=True,
                substitutions=[TeachingSubstitution(item="整体案例", original=f"X={orig_x}, W={orig_w}", adapted="X=[1,1,4,4], W=[1,1,3,3]", reason_zh="非 4D 或缺失静态卷积核尺寸。")],
                simulation=sim,
            )

        c_out, c_per_g, kh, kw = orig_w
        group = int(attrs.get("group", 1))
        strides = [int(s) for s in (attrs.get("strides") or [1, 1])[:2]]
        dilations = [int(d) for d in (attrs.get("dilations") or [1, 1])[:2]]
        pads = [int(p) for p in (attrs.get("pads") or [0, 0, 0, 0])[:4]]
        if len(pads) == 2:
            pads = [pads[0], pads[1], pads[0], pads[1]]
        auto_pad = str(attrs.get("auto_pad", "NOTSET"))

        # Check if already small enough
        if len(orig_x) == 4 and all(isinstance(d, int) and d > 0 for d in orig_x) and orig_x[0] * orig_x[1] * orig_x[2] * orig_x[3] <= 48 and c_out <= 4:
            x_arr = np.arange(1, int(np.prod(orig_x)) + 1, dtype=np.float32).reshape(orig_x)
            w_arr = np.ones(orig_w, dtype=np.float32)
            ins = [ndarray_to_tensor_data("X", x_arr, "FLOAT", "input"), ndarray_to_tensor_data("W", w_arr, "FLOAT", "weight")]
            if len(node_detail.inputs) >= 3 and not node_detail.inputs[2].is_optional_missing:
                ins.append(ndarray_to_tensor_data("B", np.arange(1, c_out + 1, dtype=np.float32), "FLOAT", "bias"))
            sim = self.simulate(inputs=ins, attrs={"strides": strides, "pads": pads, "dilations": dilations, "group": group, "auto_pad": auto_pad}, opset=node_detail.opset)
            if sim.valid:
                return TeachingAdaptationDTO(can_teach=True, can_preserve_semantics=True, reason_zh="已按真实卷积尺寸生成可逐步动画实例。", downscaled=False, substitutions=[], simulation=sim)

        # Downscale channels and spatial dimensions while keeping kernel, stride, pad, dilation, and group semantics
        is_dw = group > 1 and c_per_g == 1 and c_out >= group
        g_teach = 2 if group > 1 else 1
        c_per_g_teach = 1 if is_dw else (1 if g_teach == 2 else min(2, c_per_g))
        c_in_teach = g_teach * c_per_g_teach
        c_out_teach = g_teach if g_teach == 2 else min(2, c_out)
        kh_t = min(kh, 3)
        kw_t = min(kw, 3)
        eff_kh = dilations[0] * (kh_t - 1) + 1
        eff_kw = dilations[1] * (kw_t - 1) + 1
        h_teach = max(3, eff_kh + strides[0] - pads[0] - pads[2])
        w_teach = max(3, eff_kw + strides[1] - pads[1] - pads[3])
        h_teach = min(h_teach, 5)
        w_teach = min(w_teach, 5)

        x_arr = np.arange(1, c_in_teach * h_teach * w_teach + 1, dtype=np.float32).reshape(1, c_in_teach, h_teach, w_teach)
        w_arr = np.ones((c_out_teach, c_per_g_teach, kh_t, kw_t), dtype=np.float32)
        if w_arr.size >= 4:
            w_arr.flat[1::2] = -1.0
        ins = [ndarray_to_tensor_data("X", x_arr, "FLOAT", "input"), ndarray_to_tensor_data("W", w_arr, "FLOAT", "weight")]
        has_b = len(node_detail.inputs) >= 3 and not node_detail.inputs[2].is_optional_missing
        if has_b:
            ins.append(ndarray_to_tensor_data("B", np.ones((c_out_teach,), dtype=np.float32), "FLOAT", "bias"))

        teach_attrs = {"strides": strides, "pads": pads, "dilations": dilations, "group": g_teach, "auto_pad": auto_pad}
        sim = self.simulate(inputs=ins, attrs=teach_attrs, opset=node_detail.opset)
        subs = [
            TeachingSubstitution(item="输入 X", original=str(orig_x), adapted=str([1, c_in_teach, h_teach, w_teach]), reason_zh="缩减通道与空间高宽，保留卷积滑窗、步长、填充及分组逻辑。"),
            TeachingSubstitution(item="卷积核 W", original=str(orig_w), adapted=str([c_out_teach, c_per_g_teach, kh_t, kw_t]), reason_zh="保留核结构并用教学小权重替换原始训练权重。"),
        ]
        if has_b:
            subs.append(TeachingSubstitution(item="偏置 B", original=str(node_detail.inputs[2].shape), adapted=str([c_out_teach]), reason_zh="保留偏置相加逻辑。"))
        return TeachingAdaptationDTO(can_teach=True, can_preserve_semantics=True, reason_zh="已保留真实卷积核/步长/填充/分组语义并缩为教学规模。", downscaled=True, substitutions=subs, simulation=sim)
