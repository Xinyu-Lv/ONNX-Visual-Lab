"""Exp operator implementation with exponential curve linkage."""

from __future__ import annotations

from typing import Any
import numpy as np

from ..core.registry import register_operator
from ..core.tensor_utils import (
    MAX_ANIMATION_STEPS,
    clean_scalar,
    compute_linear_index,
    coords_from_linear,
    is_float_dtype,
    ndarray_to_tensor_data,
    tensor_data_to_ndarray,
    trace_key,
)
from ..core.types import (
    AnimationStep,
    ExplainPayload,
    FieldError,
    NodeDetailDTO,
    OperatorMetadata,
    ParamStats,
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
class ExpOperator(BaseOperator):
    def metadata(self) -> OperatorMetadata:
        return OperatorMetadata(
            op_type="Exp",
            zh_name="自然指数",
            aliases=["exp", "指数", "e^x", "自然底数指数"],
            categories=["基础数学"],
            summary_zh="对输入张量逐元素计算自然指数 y = e^x，并联动显示函数曲线位置。",
            support_status="demo",
            default_opset=13,
            min_opset=1,
            attr_schemas=[],
            presets=[
                PresetInfo(
                    id="exp_2x3",
                    name_zh="正负数与零 [2,3] 浮点示例",
                    description_zh="包含负值 (-2, -1)、0 和正值 (0.5, 1, 2)，直观体会指数放大与压缩效应。",
                ),
            ],
            supports_bias=False,
            view_hints={"primary_view": "exp_curve", "supports_bidirectional_trace": True},
        )

    def default_inputs(self, preset_id: str | None = None) -> tuple[list[TensorData], dict[str, Any], int]:
        arr = np.array([[-2.0, -1.0, 0.0], [0.5, 1.0, 2.0]], dtype=np.float32)
        return ([ndarray_to_tensor_data("input", arr, "FLOAT", "input", "输入浮点张量 X")], {}, 13)

    def validate(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ValidationResult:
        errors: list[FieldError] = []
        if not inputs:
            errors.append(FieldError(field="inputs.input", message_zh="缺少输入张量 input。"))
            return ValidationResult(valid=False, errors=errors)
        x = inputs[0]
        if not is_float_dtype(x.dtype):
            errors.append(
                FieldError(
                    field="inputs.input.dtype",
                    message_zh=f"ONNX Exp 仅支持浮点类型（FLOAT / FLOAT16 / DOUBLE），当前为 {x.dtype}。",
                    suggestion_zh="请将 dtype 切换为 FLOAT 或 FLOAT16（或先用 Cast 转换）。",
                )
            )
        return ValidationResult(valid=len(errors) == 0, errors=errors)

    def infer_shape(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> dict[str, Any]:
        s = inputs[0].shape
        return {"output_shapes": [s], "derivation_zh": f"逐元素算子不改变形状：input {s} → output {s}。"}

    def compute(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> list[TensorData]:
        x_td = inputs[0]
        arr = tensor_data_to_ndarray(x_td)
        out = np.exp(arr)
        return [ndarray_to_tensor_data("output", out, x_td.dtype, "output", "自然指数输出 e^x")]

    def generate_steps(
        self,
        inputs: list[TensorData],
        outputs: list[TensorData],
        attrs: dict[str, Any],
        opset: int,
    ) -> tuple[list[AnimationStep], TraceMap, bool, str, dict[str, Any]]:
        in_td, out_td = inputs[0], outputs[0]
        total = in_td.size
        steps: list[AnimationStep] = []
        trace_entries: dict[str, TraceEntry] = {}
        truncated = False
        trunc_note = ""

        x_vals = [float(v) for v in in_td.flat] if total > 0 else [0.0]
        xmin = min(-3.0, min(x_vals) - 0.5)
        xmax = max(3.0, max(x_vals) + 0.5)
        # Clamp curve range for safe display
        xmin = max(xmin, -8.0)
        xmax = min(xmax, 6.0)
        xs = np.linspace(xmin, xmax, 61)
        curve_samples = [{"x": round(float(xv), 4), "y": round(float(np.exp(xv)), 4)} for xv in xs]

        for lin in range(total):
            c = coords_from_linear(lin, in_td.shape)
            xv = clean_scalar(in_td.flat[lin], in_td.dtype)
            yv = clean_scalar(out_td.flat[lin], out_td.dtype)
            in_k = trace_key("input", c)
            out_k = trace_key("output", c)
            trace_entries[out_k] = TraceEntry(
                key=out_k, tensor_id="output", coords=c, linear_index=lin, value=yv,
                sources=[TraceRef(tensor_id="input", coords=c, linear_index=lin, value=xv, role="input", note_zh=f"exp({xv}) = {yv}")],
                formula_zh=f"Y{c} = e^({xv}) = {yv}",
            )
            trace_entries[in_k] = TraceEntry(
                key=in_k, tensor_id="input", coords=c, linear_index=lin, value=xv,
                targets=[TraceRef(tensor_id="output", coords=c, linear_index=lin, value=yv, role="output", note_zh=f"exp({xv}) = {yv}")],
                formula_zh=f"X{c}={xv} → Y{c}={yv}",
            )

            if len(steps) < MAX_ANIMATION_STEPS:
                gid = f"g{lin % 4}"
                badge = f"#{lin + 1}"
                steps.append(
                    AnimationStep(
                        index=lin,
                        title_zh=f"计算坐标 {c}: exp({xv}) ≈ {yv}",
                        description_zh=f"取输入元素 X{c} = {xv}，代入自然指数函数 e^x，得到 {yv}。",
                        formula_latex=rf"Y{c} = e^{{{xv}}} \approx {yv}",
                        highlights=[
                            StepHighlight(tensor_id="input", coords=c, linear_index=lin, role="input", group_id=gid, label=badge, value=xv),
                            StepHighlight(tensor_id="output", coords=c, linear_index=lin, role="output", group_id=gid, label=badge, value=yv),
                        ],
                        writes=[StepWrite(tensor_id="output", coords=c, linear_index=lin, value=yv, mode="set", group_id=gid, label=badge)],
                        extra={"point": {"x": float(xv), "y": float(yv)}},
                    )
                )
            else:
                truncated = True

        if truncated:
            trunc_note = f"元素总数 {total} 超过 {MAX_ANIMATION_STEPS}，已截断动画步骤。"

        return steps, TraceMap(entries=trace_entries), truncated, trunc_note, {
            "total_steps_estimated": total,
            "curve_samples": curve_samples,
            "x_domain": [xmin, xmax],
        }

    def explain(self, inputs: list[TensorData], outputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ExplainPayload:
        in_td, out_td = inputs[0], outputs[0]
        return ExplainPayload(
            principle_zh=(
                "Exp 是逐元素自然指数算子：对输入张量每个元素计算 e^x（e ≈ 2.7182818）。\n"
                "当 x < 0 时输出被压缩在 (0, 1) 之间；当 x = 0 时输出为 1；当 x > 0 时呈指数快速增长。"
                "在 Softmax、Sigmoid、注意力概率计算和深度学习回归头（如尺度预测）中极为常见。"
            ),
            formulas_latex=[r"Y[i] = \exp(X[i]) = e^{X[i]}"],
            shape_derivation_zh=f"逐元素映射：input {in_td.shape} → output {out_td.shape}",
            dtype_rules_zh=f"支持 FLOAT16 / FLOAT / DOUBLE，当前为 {in_td.dtype}。",
            param_stats=ParamStats(input_elements=in_td.size, output_elements=out_td.size, trainable_params=0, estimated_macs=in_td.size),
            code_numpy="import numpy as np\ny = np.exp(x)",
            code_pytorch="import torch\ny = torch.exp(x)",
            code_cpp="for (size_t i = 0; i < N; ++i) y[i] = std::exp(x[i]);",
            onnx_doc_url="https://onnx.ai/onnx/operators/onnx__Exp.html",
            deployment_notes_zh=(
                "端侧部署提示（RK3588 / RK1820）：\n"
                "1. Exp 在 NPU 上通常采用分段查找表/泰勒逼近或特定硬件单元；若对极大非对称空间特征图（如 [1,1,136,176]）直接执行，可能因通道维未对齐 C2 而产生低有效带宽。\n"
                "2. 注意大输入 x > 11 在 FP16 下易溢出为 Inf（FP16 最大约 65504，ln(65504) ≈ 11.09）。"
            ),
        )

    def adapt_from_node(self, node_detail: NodeDetailDTO) -> TeachingAdaptationDTO:
        orig = node_detail.inputs[0].shape if node_detail.inputs else []
        if all(isinstance(d, int) and d > 0 for d in orig) and len(orig) > 0 and int(np.prod(orig)) <= 24:
            arr = np.linspace(-2.0, 2.0, int(np.prod(orig)), dtype=np.float32).reshape(orig)
            sim = self.simulate(inputs=[ndarray_to_tensor_data("input", arr, "FLOAT", "input")], opset=node_detail.opset)
            return TeachingAdaptationDTO(can_teach=True, can_preserve_semantics=True, reason_zh="已按原张量形状生成指数教学实例。", downscaled=False, substitutions=[], simulation=sim)
        sim = self.simulate(opset=node_detail.opset)
        subs = [TeachingSubstitution(item="输入形状", original=str(orig), adapted="[2, 3]", reason_zh="逐元素算子对所有位置独立执行 e^x，缩为 [2,3] 展示正负与零值变化。")]
        return TeachingAdaptationDTO(can_teach=True, can_preserve_semantics=True, reason_zh="已缩为 [2,3] 教学实例。", downscaled=True, substitutions=subs, simulation=sim)
