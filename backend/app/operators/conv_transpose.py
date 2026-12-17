"""2D ConvTranspose operator implementation with scatter-add visualization and single-pass bias."""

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


@register_operator
class ConvTransposeOperator(BaseOperator):
    def metadata(self) -> OperatorMetadata:
        return OperatorMetadata(
            op_type="ConvTranspose",
            zh_name="转置卷积（反卷积）",
            aliases=["转置卷积", "反卷积", "deconv", "deconvolution", "上采样", "upsample", "ConvTranspose2d"],
            categories=["卷积与池化", "图像与采样"],
            summary_zh="将每个输入元素乘以权重核 W[C_in, C_out/group, K_h, K_w] 后按 stride 散布到输出特征图并累加重叠区域；Bias 对每个输出格只加一次。",
            support_status="demo",
            default_opset=19,
            min_opset=1,
            attr_schemas=[
                AttrSchema(name="strides", type="ints", default=[2, 2], description_zh="散布步长 [stride_h, stride_w]。stride=2 且 kernel=2 时相邻输出块无重叠；stride=1 时会产生大量重叠累加。"),
                AttrSchema(name="pads", type="ints", default=[0, 0, 0, 0], description_zh="输出裁剪边界 [pad_top, pad_left, pad_bottom, pad_right]。"),
                AttrSchema(name="dilations", type="ints", default=[1, 1], description_zh="核内元素膨胀间距 [dil_h, dil_w]。"),
                AttrSchema(name="output_padding", type="ints", default=[0, 0], description_zh="在输出右侧/底侧额外追加的零像素数 [op_h, op_w]。"),
                AttrSchema(name="group", type="int", default=1, min_value=1, description_zh="分组数。"),
            ],
            presets=[
                PresetInfo(
                    id="default_stride2",
                    name_zh="基础散布上采样 X=[1,2,2,2], W=[2,1,2,2], stride=2",
                    description_zh="展示 2 个输入通道各自乘以对应 2×2 核，散布并融合成 1 个 4×4 输出通道。",
                ),
                PresetInfo(
                    id="multi_out_stride2",
                    name_zh="多输出通道 W=[2,2,2,2], stride=2",
                    description_zh="展示同一输入元素如何通过 W[ic, oc, :, :] 中不同的切片参与不同输出通道。",
                ),
                PresetInfo(
                    id="overlap_stride1_bias",
                    name_zh="重叠累加 + Bias (stride=1)",
                    description_zh="将 stride 调为 1 并启用偏置 B，清晰展示重叠输出位置逐步累加以及 Bias 每格只加一次。",
                ),
            ],
            supports_bias=True,
            view_hints={
                "primary_view": "conv_transpose_scatter",
                "weight_layout_label": "ConvTranspose 权重轴顺序: [C_in, C_out/group, K_h, K_w]（与 Conv 的 [C_out, C_in/g, K_h, K_w] 相反！）",
            },
        )

    def default_inputs(self, preset_id: str | None = None) -> tuple[list[TensorData], dict[str, Any], int]:
        x = np.arange(1, 9, dtype=np.float32).reshape(1, 2, 2, 2)
        if preset_id == "multi_out_stride2":
            w = np.array(
                [
                    [[[1, 2], [3, 4]], [[-1, 0], [0, 1]]],
                    [[[1, 1], [1, 1]], [[2, -1], [0, 1]]],
                ],
                dtype=np.float32,
            )  # [C_in=2, C_out=2, 2, 2]
            return (
                [
                    ndarray_to_tensor_data("X", x, "FLOAT", "input", "输入特征图 [1,2,2,2]"),
                    ndarray_to_tensor_data("W", w, "FLOAT", "weight", "权重 [C_in=2, C_out=2, 2, 2]"),
                ],
                {"strides": [2, 2], "pads": [0, 0, 0, 0], "dilations": [1, 1], "output_padding": [0, 0], "group": 1},
                19,
            )
        if preset_id == "overlap_stride1_bias":
            w = np.array([[[[1, 2], [3, 4]]], [[[1, 0], [0, 1]]]], dtype=np.float32)  # [2,1,2,2]
            b = np.array([10.0], dtype=np.float32)
            return (
                [
                    ndarray_to_tensor_data("X", x, "FLOAT", "input", "输入特征图 [1,2,2,2]"),
                    ndarray_to_tensor_data("W", w, "FLOAT", "weight", "权重 [C_in=2, C_out=1, 2, 2]"),
                    ndarray_to_tensor_data("B", b, "FLOAT", "bias", "偏置 [C_out=1]（每格仅加一次）"),
                ],
                {"strides": [1, 1], "pads": [0, 0, 0, 0], "dilations": [1, 1], "output_padding": [0, 0], "group": 1},
                19,
            )

        # Default: X=[1,2,2,2], W=[2,1,2,2], stride=2
        w = np.array([[[[1, 2], [3, 4]]], [[[1, 0], [0, 1]]]], dtype=np.float32)
        return (
            [
                ndarray_to_tensor_data("X", x, "FLOAT", "input", "输入特征图 [N=1, C_in=2, H=2, W=2]"),
                ndarray_to_tensor_data("W", w, "FLOAT", "weight", "权重 [C_in=2, C_out/g=1, K_h=2, K_w=2]"),
            ],
            {"strides": [2, 2], "pads": [0, 0, 0, 0], "dilations": [1, 1], "output_padding": [0, 0], "group": 1},
            19,
        )

    def validate(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ValidationResult:
        errors: list[FieldError] = []
        if len(inputs) < 2:
            errors.append(FieldError(field="inputs", message_zh="ConvTranspose 至少需要输入 X 和权重 W。"))
            return ValidationResult(valid=False, errors=errors)

        x, w = inputs[0], inputs[1]
        if len(x.shape) != 4:
            errors.append(FieldError(field="inputs.X.shape", message_zh=f"要求 4D 输入 [N, C_in, H, W]，当前为 {x.shape}。"))
        if len(w.shape) != 4:
            errors.append(FieldError(field="inputs.W.shape", message_zh=f"ConvTranspose 权重 W 必须为 4D [C_in, C_out/group, K_h, K_w]，当前为 {w.shape}。"))

        group = int(attrs.get("group", 1))
        strides = attrs.get("strides", [1, 1])
        pads = attrs.get("pads", [0, 0, 0, 0])
        dilations = attrs.get("dilations", [1, 1])
        out_pad = attrs.get("output_padding", [0, 0])

        if group < 1:
            errors.append(FieldError(field="attrs.group", message_zh="group 必须 >= 1。"))
        if len(strides) != 2 or any(int(s) < 1 for s in strides):
            errors.append(FieldError(field="attrs.strides", message_zh="strides 必须为 2 个正整数。"))
        if len(dilations) != 2 or any(int(d) < 1 for d in dilations):
            errors.append(FieldError(field="attrs.dilations", message_zh="dilations 必须为 2 个正整数。"))
        if len(pads) != 4 or any(int(p) < 0 for p in pads):
            errors.append(FieldError(field="attrs.pads", message_zh="pads 必须为 4 个非负整数。"))
        if len(out_pad) != 2 or any(int(op) < 0 for op in out_pad):
            errors.append(FieldError(field="attrs.output_padding", message_zh="output_padding 必须为 2 个非负整数。"))

        if len(x.shape) == 4 and len(w.shape) == 4 and group >= 1:
            _, c_in, h_in, w_in = x.shape
            w_cin, oc_per_g, kh, kw = w.shape
            if w_cin != c_in:
                errors.append(
                    FieldError(
                        field="inputs.W.shape",
                        message_zh=f"ConvTranspose 权重第 0 维必须等于 C_in={c_in}（注意不同于 Conv 的 [C_out, C_in/g, ...]），当前 W.shape[0]={w_cin}。",
                        suggestion_zh=f"将 W 第 0 维改为 {c_in}。",
                    )
                )
            if c_in % group != 0:
                errors.append(FieldError(field="attrs.group", message_zh=f"C_in={c_in} 不能被 group={group} 整除。"))
            c_out = oc_per_g * group
            if len(inputs) >= 3 and inputs[2] is not None:
                b = inputs[2]
                if len(b.shape) != 1 or b.shape[0] != c_out:
                    errors.append(FieldError(field="inputs.B.shape", message_zh=f"偏置 B 长度必须等于 C_out={c_out}，当前为 {b.shape}。"))

            if len(strides) == 2 and len(dilations) == 2 and len(pads) == 4 and len(out_pad) == 2:
                h_out = (h_in - 1) * int(strides[0]) - int(pads[0]) - int(pads[2]) + int(dilations[0]) * (kh - 1) + int(out_pad[0]) + 1
                w_out = (w_in - 1) * int(strides[1]) - int(pads[1]) - int(pads[3]) + int(dilations[1]) * (kw - 1) + int(out_pad[1]) + 1
                if h_out <= 0 or w_out <= 0:
                    errors.append(FieldError(field="attrs.pads", message_zh=f"计算得到输出尺寸 [{h_out}, {w_out}] <= 0，请减小 pads 或增大输入。"))

        return ValidationResult(valid=len(errors) == 0, errors=errors)

    def _out_hw(self, h_in: int, w_in: int, kh: int, kw: int, attrs: dict[str, Any]) -> tuple[int, int]:
        strides = [int(s) for s in attrs.get("strides", [1, 1])]
        pads = [int(p) for p in attrs.get("pads", [0, 0, 0, 0])]
        dilations = [int(d) for d in attrs.get("dilations", [1, 1])]
        out_pad = [int(op) for op in attrs.get("output_padding", [0, 0])]
        h_out = (h_in - 1) * strides[0] - pads[0] - pads[2] + dilations[0] * (kh - 1) + out_pad[0] + 1
        w_out = (w_in - 1) * strides[1] - pads[1] - pads[3] + dilations[1] * (kw - 1) + out_pad[1] + 1
        return h_out, w_out

    def infer_shape(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> dict[str, Any]:
        n, _, h_in, w_in = inputs[0].shape
        _, oc_per_g, kh, kw = inputs[1].shape
        group = int(attrs.get("group", 1))
        c_out = oc_per_g * group
        h_out, w_out = self._out_hw(h_in, w_in, kh, kw, attrs)
        return {
            "output_shapes": [[n, c_out, h_out, w_out]],
            "derivation_zh": f"ConvTranspose 权重 [C_in={inputs[0].shape[1]}, C_out/g={oc_per_g}, {kh}, {kw}] → 输出 [{n}, {c_out}, {h_out}, {w_out}]。",
        }

    def compute(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> list[TensorData]:
        x_arr = tensor_data_to_ndarray(inputs[0]).astype(np.float64)
        w_arr = tensor_data_to_ndarray(inputs[1]).astype(np.float64)
        b_arr = tensor_data_to_ndarray(inputs[2]).astype(np.float64) if len(inputs) >= 3 and inputs[2] is not None else None

        n, c_in, h_in, w_in = x_arr.shape
        _, oc_per_g, kh, kw = w_arr.shape
        group = int(attrs.get("group", 1))
        c_out = oc_per_g * group
        strides = [int(s) for s in attrs.get("strides", [1, 1])]
        pads = [int(p) for p in attrs.get("pads", [0, 0, 0, 0])]
        dilations = [int(d) for d in attrs.get("dilations", [1, 1])]
        h_out, w_out = self._out_hw(h_in, w_in, kh, kw, attrs)

        out = np.zeros((n, c_out, h_out, w_out), dtype=np.float64)
        ic_per_g = c_in // group

        for ni in range(n):
            for ic in range(c_in):
                g = ic // ic_per_g
                oc_base = g * oc_per_g
                for oc_loc in range(oc_per_g):
                    oc = oc_base + oc_loc
                    for hi in range(h_in):
                        for wi in range(w_in):
                            xv = x_arr[ni, ic, hi, wi]
                            for k_h in range(kh):
                                ho = hi * strides[0] - pads[0] + k_h * dilations[0]
                                if ho < 0 or ho >= h_out:
                                    continue
                                for k_w in range(kw):
                                    wo = wi * strides[1] - pads[1] + k_w * dilations[1]
                                    if wo < 0 or wo >= w_out:
                                        continue
                                    out[ni, oc, ho, wo] += xv * w_arr[ic, oc_loc, k_h, k_w]

        if b_arr is not None:
            for oc in range(c_out):
                out[:, oc, :, :] += b_arr[oc]

        return [ndarray_to_tensor_data("Y", out, inputs[0].dtype, "output", "转置卷积上采样输出特征图")]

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
        _, oc_per_g, kh, kw = w_arr.shape
        _, c_out, h_out, w_out = y_arr.shape
        group = int(attrs.get("group", 1))
        ic_per_g = c_in // group
        strides = [int(s) for s in attrs.get("strides", [1, 1])]
        pads = [int(p) for p in attrs.get("pads", [0, 0, 0, 0])]
        dilations = [int(d) for d in attrs.get("dilations", [1, 1])]

        running = np.zeros((n, c_out, h_out, w_out), dtype=np.float64)
        out_sources: dict[str, list[TraceRef]] = {}
        in_targets: dict[str, list[TraceRef]] = {}

        steps: list[AnimationStep] = []
        total_est = n * c_in * oc_per_g * h_in * w_in + (n * c_out if b_arr is not None else 0)
        truncated = False
        trunc_note = ""

        # Input-driven scatter-add steps: one input pixel × one kernel slice -> patch in output
        for ni in range(n):
            for oc_loc in range(oc_per_g):
                for ic in range(c_in):
                    g = ic // ic_per_g
                    oc = g * oc_per_g + oc_loc
                    for hi in range(h_in):
                        for wi in range(w_in):
                            in_c = [ni, ic, hi, wi]
                            in_lin = compute_linear_index(in_c, x_td.shape)
                            x_val = clean_scalar(x_arr[ni, ic, hi, wi], x_td.dtype)
                            gid = f"g{ic % 4}"

                            highlights: list[StepHighlight] = [
                                StepHighlight(tensor_id="X", coords=in_c, linear_index=in_lin, role="input", group_id=gid, label=f"X_in", value=x_val)
                            ]
                            writes: list[StepWrite] = []
                            partials: list[PartialCalcItem] = []

                            for k_h in range(kh):
                                for k_w in range(kw):
                                    w_c = [ic, oc_loc, k_h, k_w]
                                    w_val = clean_scalar(w_arr[ic, oc_loc, k_h, k_w], w_td.dtype)
                                    ho = hi * strides[0] - pads[0] + k_h * dilations[0]
                                    wo = wi * strides[1] - pads[1] + k_w * dilations[1]
                                    highlights.append(StepHighlight(tensor_id="W", coords=w_c, linear_index=compute_linear_index(w_c, w_td.shape), role="weight", group_id=gid, label="w", value=w_val))

                                    if 0 <= ho < h_out and 0 <= wo < w_out:
                                        out_c = [ni, oc, ho, wo]
                                        out_lin = compute_linear_index(out_c, y_td.shape)
                                        prev_acc = clean_scalar(running[ni, oc, ho, wo], y_td.dtype)
                                        delta = float(x_val) * float(w_val)
                                        running[ni, oc, ho, wo] += delta
                                        new_acc = clean_scalar(running[ni, oc, ho, wo], y_td.dtype)
                                        is_overlap = out_sources.get(trace_key("Y", out_c), []) != []

                                        out_sources.setdefault(trace_key("Y", out_c), []).append(
                                            TraceRef(tensor_id="X", coords=in_c, linear_index=in_lin, value=x_val, role="input", note_zh=f"× W{w_c}={w_val} (贡献 {clean_scalar(delta, y_td.dtype)})")
                                        )
                                        in_targets.setdefault(trace_key("X", in_c), []).append(
                                            TraceRef(tensor_id="Y", coords=out_c, linear_index=out_lin, value=clean_scalar(y_arr[ni, oc, ho, wo], y_td.dtype), role="output", note_zh=f"经 W{w_c}={w_val}")
                                        )

                                        highlights.append(
                                            StepHighlight(
                                                tensor_id="Y",
                                                coords=out_c,
                                                linear_index=out_lin,
                                                role="output",
                                                group_id="overlap" if is_overlap else gid,
                                                label="+=" if is_overlap else "写",
                                                value=new_acc,
                                            )
                                        )
                                        writes.append(
                                            StepWrite(
                                                tensor_id="Y",
                                                coords=out_c,
                                                linear_index=out_lin,
                                                value=new_acc,
                                                mode="accumulate",
                                                group_id="overlap" if is_overlap else gid,
                                                label="+=" if is_overlap else "写",
                                                delta=clean_scalar(delta, y_td.dtype),
                                            )
                                        )
                                        partials.append(
                                            PartialCalcItem(
                                                label=f"→ Y[{oc},{ho},{wo}]" + (" (重叠累加)" if is_overlap else ""),
                                                input_coords=in_c,
                                                input_val=x_val,
                                                weight_coords=w_c,
                                                weight_val=w_val,
                                                product=clean_scalar(delta, y_td.dtype),
                                                running_sum=new_acc,
                                                note_zh=f"旧值 {prev_acc} + {clean_scalar(delta, y_td.dtype)} = {new_acc}",
                                            )
                                        )

                            if len(steps) < MAX_ANIMATION_STEPS:
                                ho0, wo0 = hi * strides[0] - pads[0], wi * strides[1] - pads[1]
                                steps.append(
                                    AnimationStep(
                                        index=len(steps),
                                        title_zh=f"输入 X[{ni},{ic},{hi},{wi}]={x_val} × 核 W[{ic},{oc_loc},:,:] 散布累加到输出 C{oc}",
                                        description_zh=(
                                            f"取出输入值 {x_val} 与权重核 W[{ic},{oc_loc},:,:] 逐项相乘，写入输出通道 C{oc} 的左上角起点 ({ho0},{wo0}) 对应区域；"
                                            "若该位置已有其他输入通道或相邻窗口贡献，则执行 += 重叠累加。"
                                        ),
                                        formula_latex=rf"Y[{ni},{oc},{hi}\cdot {strides[0]}+k_h,{wi}\cdot {strides[1]}+k_w] \mathrel{{+}}= X[{ni},{ic},{hi},{wi}]\cdot W[{ic},{oc_loc},k_h,k_w]",
                                        highlights=highlights,
                                        writes=writes,
                                        partial_calcs=partials,
                                    )
                                )
                            else:
                                truncated = True

        # Add bias ONCE per output element at the end
        if b_arr is not None:
            for ni in range(n):
                for oc in range(c_out):
                    b_val = clean_scalar(b_arr[oc], b_td.dtype)
                    highlights = [StepHighlight(tensor_id="B", coords=[oc], linear_index=oc, role="bias", group_id="bias", label="Bias", value=b_val)]
                    writes = []
                    partials = []
                    for ho in range(h_out):
                        for wo in range(w_out):
                            out_c = [ni, oc, ho, wo]
                            out_lin = compute_linear_index(out_c, y_td.shape)
                            prev = clean_scalar(running[ni, oc, ho, wo], y_td.dtype)
                            running[ni, oc, ho, wo] += float(b_val)
                            new_val = clean_scalar(running[ni, oc, ho, wo], y_td.dtype)
                            out_sources.setdefault(trace_key("Y", out_c), []).append(
                                TraceRef(tensor_id="B", coords=[oc], linear_index=oc, value=b_val, role="bias", note_zh="偏置每输出格仅加一次")
                            )
                            highlights.append(StepHighlight(tensor_id="Y", coords=out_c, linear_index=out_lin, role="output", group_id="bias", label="+B", value=new_val))
                            writes.append(StepWrite(tensor_id="Y", coords=out_c, linear_index=out_lin, value=new_val, mode="accumulate", group_id="bias", label="+B", delta=b_val))
                            if len(partials) < 16:
                                partials.append(PartialCalcItem(label=f"Y[{oc},{ho},{wo}] + B[{oc}]", weight_coords=[oc], weight_val=b_val, product=b_val, running_sum=new_val, note_zh=f"{prev} + {b_val} = {new_val}"))

                    if len(steps) < MAX_ANIMATION_STEPS:
                        steps.append(
                            AnimationStep(
                                index=len(steps),
                                title_zh=f"添加通道偏置 B[{oc}] = {b_val}（每个输出格只加一次）",
                                description_zh=f"所有输入通道散布累加完毕后，对输出通道 C{oc} 的每个格统一加一次偏置 B[{oc}]={b_val}。",
                                formula_latex=rf"Y[{ni},{oc},:,:] \leftarrow Y[{ni},{oc},:,:] + B[{oc}]",
                                highlights=highlights,
                                writes=writes,
                                partial_calcs=partials,
                            )
                        )
                    else:
                        truncated = True

        trace_entries: dict[str, TraceEntry] = {}
        for out_k, refs in out_sources.items():
            coords = [int(c) for c in out_k.split(":")[1].split(",")]
            val = clean_scalar(y_arr[tuple(coords)], y_td.dtype)
            trace_entries[out_k] = TraceEntry(
                key=out_k,
                tensor_id="Y",
                coords=coords,
                linear_index=compute_linear_index(coords, y_td.shape),
                value=val,
                sources=refs,
                formula_zh=f"Y{coords} 由 {len(refs)} 项散布乘加/偏置叠加得到 = {val}",
            )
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
                formula_zh=f"X{coords}={val} 散布影响了 {len(refs)} 个输出位置。",
            )

        if truncated:
            trunc_note = f"步骤数 {total_est} 超过上限 {MAX_ANIMATION_STEPS}，已截取前 {MAX_ANIMATION_STEPS} 步。"

        extra = {
            "total_steps_estimated": total_est,
            "weight_layout": "ConvTranspose W: [C_in, C_out/group, K_h, K_w] | 对比 Conv W: [C_out, C_in/group, K_h, K_w]",
        }
        return steps, TraceMap(entries=trace_entries), truncated, trunc_note, extra

    def explain(self, inputs: list[TensorData], outputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ExplainPayload:
        x_td, w_td, y_td = inputs[0], inputs[1], outputs[0]
        b_td = inputs[2] if len(inputs) >= 3 else None
        strides = attrs.get("strides", [1, 1])
        pads = attrs.get("pads", [0, 0, 0, 0])
        return ExplainPayload(
            principle_zh=(
                "转置卷积（ConvTranspose，常被俗称为反卷积）的数学过程等价于对前向卷积矩阵做转置，在空间维直观理解为“输入驱动的散布累加”：\n"
                "1. 每个输入元素 X[n, ic, hi, wi] 乘以整块权重核 W[ic, oc_local, :, :]，落到输出区域起点 (hi*stride_h - pad_top, wi*stride_w - pad_left)。\n"
                "2. 当 stride < kernel 时（如 stride=1, kernel=2），多个输入元素的输出块相互重叠，必须执行加法累加。\n"
                "3. 若有偏置 B，它在所有通道和空间累加结束后对每个输出元素只加一次，而不是随每个输入块重复相加。\n"
                "4. 权重轴顺序对比：Conv 为 [C_out, C_in/group, Kh, Kw]，而 ConvTranspose 为 [C_in, C_out/group, Kh, Kw]！"
            ),
            formulas_latex=[
                r"Y[n, c_o, h_i s_h - p_t + k_h d_h,\; w_i s_w - p_l + k_w d_w] \mathrel{+}= X[n, c_i, h_i, w_i] \cdot W[c_i, c_o \bmod \tfrac{C_{out}}{g}, k_h, k_w]",
                r"H_{out} = (H_{in}-1)\cdot s_h - p_t - p_b + d_h(K_h-1) + \text{op}_h + 1",
            ],
            shape_derivation_zh=f"X {x_td.shape}, W {w_td.shape}, strides={strides}, pads={pads} → Y {y_td.shape}",
            dtype_rules_zh=f"输入、权重、输出同为 {x_td.dtype}。",
            param_stats=ParamStats(
                input_elements=x_td.size,
                weight_elements=w_td.size,
                bias_elements=b_td.size if b_td else 0,
                output_elements=y_td.size,
                trainable_params=w_td.size + (b_td.size if b_td else 0),
                estimated_macs=x_td.size * w_td.shape[1] * w_td.shape[2] * w_td.shape[3],
            ),
            code_numpy="# 输入驱动散布累加或等价零插值普通卷积",
            code_pytorch=f"import torch.nn.functional as F\ny = F.conv_transpose2d(x, w, bias=b, stride={strides}, padding=({pads[0]}, {pads[1]}))",
            code_cpp="// scatter-add: for each input (hi,wi) and kernel (kh,kw): Y[ho][wo] += X[hi][wi] * W[ic][oc][kh][kw]; finally += B[oc]",
            onnx_doc_url="https://onnx.ai/onnx/operators/onnx__ConvTranspose.html",
            deployment_notes_zh=(
                "端侧部署提示（RK3588 / RK1820）：\n"
                "1. ConvTranspose 在部分硬件上会先插零转成大特征图卷积，导致工作区膨胀；若 kernel 能被 stride 整除或无偏置，有时可等价改写为 1×1 Conv + DepthToSpace 消除棋盘效应。\n"
                "2. 注意量化部署时重叠累加点动态范围增大，需关注输出 scale 校准。"
            ),
        )

    def adapt_from_node(self, node_detail: NodeDetailDTO) -> TeachingAdaptationDTO:
        attrs: dict[str, Any] = {"strides": [1, 1], "pads": [0, 0, 0, 0], "dilations": [1, 1], "output_padding": [0, 0], "group": 1}
        for a in node_detail.attributes:
            if a.name in attrs and a.value is not None:
                attrs[a.name] = a.value

        orig_x = node_detail.inputs[0].shape if len(node_detail.inputs) >= 1 else []
        orig_w = node_detail.inputs[1].shape if len(node_detail.inputs) >= 2 else []
        if len(orig_w) != 4 or not all(isinstance(d, int) and d > 0 for d in orig_w):
            sim = self.simulate(opset=node_detail.opset)
            return TeachingAdaptationDTO(can_teach=True, can_preserve_semantics=False, reason_zh="真实 ConvTranspose 核维度缺失或非 4D，已展示默认 2×2 stride=2 教学实例。", downscaled=True, substitutions=[], simulation=sim)

        c_in, oc_per_g, kh, kw = orig_w
        strides = [int(s) for s in (attrs.get("strides") or [1, 1])[:2]]
        pads = [int(p) for p in (attrs.get("pads") or [0, 0, 0, 0])[:4]]
        if len(pads) == 2:
            pads = [pads[0], pads[1], pads[0], pads[1]]
        dilations = [int(d) for d in (attrs.get("dilations") or [1, 1])[:2]]
        out_pad = [int(op) for op in (attrs.get("output_padding") or [0, 0])[:2]]
        group = int(attrs.get("group", 1))

        # Downscale e.g. X=[1,128,68,88], W=[128,128,2,2] -> X=[1,2,2,2], W=[2,2,2,2]
        g_t = 2 if group > 1 else 1
        cin_t = g_t if g_t == 2 else min(2, c_in)
        oc_per_g_t = 1 if g_t == 2 else min(2, oc_per_g)
        kh_t, kw_t = min(kh, 3), min(kw, 3)
        h_t, w_t = 2, 2

        x_arr = np.arange(1, cin_t * h_t * w_t + 1, dtype=np.float32).reshape(1, cin_t, h_t, w_t)
        w_arr = np.ones((cin_t, oc_per_g_t, kh_t, kw_t), dtype=np.float32)
        if w_arr.size >= 4:
            for idx in range(w_arr.size):
                w_arr.flat[idx] = float((idx % 4) + 1)
        ins = [ndarray_to_tensor_data("X", x_arr, "FLOAT", "input"), ndarray_to_tensor_data("W", w_arr, "FLOAT", "weight")]
        has_b = len(node_detail.inputs) >= 3 and not node_detail.inputs[2].is_optional_missing
        if has_b:
            ins.append(ndarray_to_tensor_data("B", np.ones((oc_per_g_t * g_t,), dtype=np.float32), "FLOAT", "bias"))

        teach_attrs = {"strides": strides, "pads": pads, "dilations": dilations, "output_padding": out_pad, "group": g_t}
        sim = self.simulate(inputs=ins, attrs=teach_attrs, opset=node_detail.opset)
        subs = [
            TeachingSubstitution(item="输入 X", original=str(orig_x), adapted=str([1, cin_t, h_t, w_t]), reason_zh="缩为 2×2 小空间尺寸与 2 通道，保留转置卷积上采样与通道融合逻辑。"),
            TeachingSubstitution(item="权重 W", original=str(orig_w), adapted=str([cin_t, oc_per_g_t, kh_t, kw_t]), reason_zh="保留核尺寸、步长、填充与轴序 [C_in, C_out/g, Kh, Kw]。"),
        ]
        if not sim.valid:
            # Fallback to zero pads if large pads caused negative out_hw on 2x2
            teach_attrs["pads"] = [0, 0, 0, 0]
            sim = self.simulate(inputs=ins, attrs=teach_attrs, opset=node_detail.opset)
            subs.append(TeachingSubstitution(item="pads", original=str(pads), adapted="[0, 0, 0, 0]", reason_zh="缩小空间尺寸后原 pads 导致输出非正，已归零 pads 以便演示。"))
        return TeachingAdaptationDTO(can_teach=True, can_preserve_semantics=True, reason_zh="已保留核大小、步长及通道融合逻辑并缩为 2×2 教学案例。", downscaled=True, substitutions=subs, simulation=sim)
