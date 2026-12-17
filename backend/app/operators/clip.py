"""Clip operator implementation (Opset 11+ optional min/max tensor inputs) with number-line visualization."""

from __future__ import annotations

from typing import Any
import numpy as np

from ..core.registry import register_operator
from ..core.tensor_utils import (
    MAX_ANIMATION_STEPS,
    clean_scalar,
    coords_from_linear,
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
class ClipOperator(BaseOperator):
    def metadata(self) -> OperatorMetadata:
        return OperatorMetadata(
            op_type="Clip",
            zh_name="区间裁剪（限幅）",
            aliases=["clip", "clamp", "截断", "限幅", "relu6"],
            categories=["基础数学", "激活"],
            summary_zh="将输入张量每个元素限制在闭区间 [min, max] 内；教学默认区间为 [-4, 5]。",
            support_status="demo",
            default_opset=13,
            min_opset=1,
            attr_schemas=[],
            presets=[
                PresetInfo(
                    id="clip_neg4_5",
                    name_zh="区间 [-4, 5] 裁剪演示 [2,4]",
                    description_zh="覆盖小于下限 (-6)、边界 (-4, 5)、区间内 (-1.5, 0, 2.5) 和超过上限 (7.5, 10) 的全部情况。",
                ),
                PresetInfo(
                    id="relu6_0_6",
                    name_zh="ReLU6 限幅 [0, 6]",
                    description_zh="端侧量化模型常用的 [0, 6] 激活限幅，防止动态范围过大。",
                ),
            ],
            supports_bias=False,
            view_hints={"primary_view": "clip_numberline", "supports_bidirectional_trace": True},
        )

    def default_inputs(self, preset_id: str | None = None) -> tuple[list[TensorData], dict[str, Any], int]:
        if preset_id == "relu6_0_6":
            x = np.array([[-2.0, 0.0, 2.5, 4.0], [5.9, 6.0, 7.5, 12.0]], dtype=np.float32)
            mn = np.array(0.0, dtype=np.float32)
            mx = np.array(6.0, dtype=np.float32)
        else:
            x = np.array([[-6.0, -4.0, -1.5, 0.0], [2.5, 5.0, 7.5, 10.0]], dtype=np.float32)
            mn = np.array(-4.0, dtype=np.float32)
            mx = np.array(5.0, dtype=np.float32)

        return (
            [
                ndarray_to_tensor_data("input", x, "FLOAT", "input", "待裁剪输入张量"),
                ndarray_to_tensor_data("min", mn, "FLOAT", "input", "可选输入：下限 min（Opset 11+ 为标量输入而非属性）"),
                ndarray_to_tensor_data("max", mx, "FLOAT", "input", "可选输入：上限 max（Opset 11+ 为标量输入而非属性）"),
            ],
            {},
            13,
        )

    def _get_bounds(self, inputs: list[TensorData], attrs: dict[str, Any]) -> tuple[float | None, float | None]:
        min_v: float | None = None
        max_v: float | None = None
        if len(inputs) >= 2 and inputs[1] is not None and len(inputs[1].flat) > 0:
            min_v = float(inputs[1].flat[0])
        elif "min" in attrs and attrs["min"] is not None:
            min_v = float(attrs["min"])

        if len(inputs) >= 3 and inputs[2] is not None and len(inputs[2].flat) > 0:
            max_v = float(inputs[2].flat[0])
        elif "max" in attrs and attrs["max"] is not None:
            max_v = float(attrs["max"])
        return min_v, max_v

    def validate(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ValidationResult:
        errors: list[FieldError] = []
        if not inputs:
            errors.append(FieldError(field="inputs.input", message_zh="缺少输入张量 input。"))
            return ValidationResult(valid=False, errors=errors)

        min_v, max_v = self._get_bounds(inputs, attrs)
        if len(inputs) >= 2 and inputs[1] is not None and inputs[1].size != 1 and len(inputs[1].flat) > 0:
            errors.append(FieldError(field="inputs.min.shape", message_zh=f"ONNX Clip 的 min 必须为标量（0D），当前为 {inputs[1].shape}。"))
        if len(inputs) >= 3 and inputs[2] is not None and inputs[2].size != 1 and len(inputs[2].flat) > 0:
            errors.append(FieldError(field="inputs.max.shape", message_zh=f"ONNX Clip 的 max 必须为标量（0D），当前为 {inputs[2].shape}。"))
        if min_v is not None and max_v is not None and min_v > max_v:
            errors.append(
                FieldError(
                    field="inputs.min",
                    message_zh=f"裁剪区间非法：下限 min={min_v} 大于上限 max={max_v}。",
                    suggestion_zh=f"请确保 min <= max（例如默认 [-4, 5]）。",
                )
            )
        return ValidationResult(valid=len(errors) == 0, errors=errors)

    def infer_shape(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> dict[str, Any]:
        s = inputs[0].shape
        min_v, max_v = self._get_bounds(inputs, attrs)
        return {
            "output_shapes": [s],
            "derivation_zh": f"输入 {s} 限制在 [{min_v if min_v is not None else '-∞'}, {max_v if max_v is not None else '+∞'}] → 输出 {s}。",
        }

    def compute(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> list[TensorData]:
        x_td = inputs[0]
        arr = tensor_data_to_ndarray(x_td)
        min_v, max_v = self._get_bounds(inputs, attrs)
        out = np.clip(arr, a_min=min_v, a_max=max_v)
        return [ndarray_to_tensor_data("output", out, x_td.dtype, "output", "区间裁剪输出张量")]

    def generate_steps(
        self,
        inputs: list[TensorData],
        outputs: list[TensorData],
        attrs: dict[str, Any],
        opset: int,
    ) -> tuple[list[AnimationStep], TraceMap, bool, str, dict[str, Any]]:
        in_td, out_td = inputs[0], outputs[0]
        min_v, max_v = self._get_bounds(inputs, attrs)
        total = in_td.size
        steps: list[AnimationStep] = []
        trace_entries: dict[str, TraceEntry] = {}
        truncated = False
        trunc_note = ""

        for lin in range(total):
            c = coords_from_linear(lin, in_td.shape)
            xv = clean_scalar(in_td.flat[lin], in_td.dtype)
            yv = clean_scalar(out_td.flat[lin], out_td.dtype)
            xf = float(xv)
            if min_v is not None and xf < min_v:
                status = "below_min"
                status_zh = f"低于下限 {min_v}，被截断为 {yv}"
            elif max_v is not None and xf > max_v:
                status = "above_max"
                status_zh = f"高于上限 {max_v}，被截断为 {yv}"
            else:
                status = "in_range"
                status_zh = f"落在区间内，保持原值 {yv}"

            in_k = trace_key("input", c)
            out_k = trace_key("output", c)
            trace_entries[out_k] = TraceEntry(
                key=out_k, tensor_id="output", coords=c, linear_index=lin, value=yv,
                sources=[TraceRef(tensor_id="input", coords=c, linear_index=lin, value=xv, role="input", note_zh=status_zh)],
                formula_zh=f"Y{c} = clip({xv}, {min_v}, {max_v}) = {yv} ({status_zh})",
            )
            trace_entries[in_k] = TraceEntry(
                key=in_k, tensor_id="input", coords=c, linear_index=lin, value=xv,
                targets=[TraceRef(tensor_id="output", coords=c, linear_index=lin, value=yv, role="output", note_zh=status_zh)],
                formula_zh=f"X{c}={xv} → Y{c}={yv} ({status_zh})",
            )

            if len(steps) < MAX_ANIMATION_STEPS:
                gid = f"g{lin % 4}"
                badge = f"#{lin + 1}"
                hl = [
                    StepHighlight(tensor_id="input", coords=c, linear_index=lin, role="input", group_id=gid, label=badge, value=xv),
                    StepHighlight(tensor_id="output", coords=c, linear_index=lin, role="output", group_id=gid, label=badge, value=yv),
                ]
                if len(inputs) >= 2 and inputs[1] is not None and len(inputs[1].flat) > 0:
                    hl.append(StepHighlight(tensor_id="min", coords=[], linear_index=0, role="input", group_id="min", label="min", value=clean_scalar(min_v, in_td.dtype)))
                if len(inputs) >= 3 and inputs[2] is not None and len(inputs[2].flat) > 0:
                    hl.append(StepHighlight(tensor_id="max", coords=[], linear_index=0, role="input", group_id="max", label="max", value=clean_scalar(max_v, in_td.dtype)))

                min_tex = str(min_v) if min_v is not None else r"-\infty"
                max_tex = str(max_v) if max_v is not None else r"+\infty"
                steps.append(
                    AnimationStep(
                        index=lin,
                        title_zh=f"裁剪坐标 {c}: {xv} → {yv}",
                        description_zh=f"检查元素 X{c}={xv} 与区间 [{min_v}, {max_v}] 的关系：{status_zh}。",
                        formula_latex=rf"Y{c} = \min(\max({xv}, {min_tex}), {max_tex}) = {yv}",
                        highlights=hl,
                        writes=[StepWrite(tensor_id="output", coords=c, linear_index=lin, value=yv, mode="set", group_id=gid, label=badge)],
                        extra={"interval_status": status, "x": xf, "y": float(yv), "min": min_v, "max": max_v},
                    )
                )
            else:
                truncated = True

        if truncated:
            trunc_note = f"元素总数 {total} 超过 {MAX_ANIMATION_STEPS}，已截断动画步骤。"

        return steps, TraceMap(entries=trace_entries), truncated, trunc_note, {
            "total_steps_estimated": total,
            "bounds": {"min": min_v, "max": max_v},
        }

    def explain(self, inputs: list[TensorData], outputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ExplainPayload:
        in_td, out_td = inputs[0], outputs[0]
        min_v, max_v = self._get_bounds(inputs, attrs)
        return ExplainPayload(
            principle_zh=(
                "Clip 将张量所有元素夹紧在 [min, max] 区间内：小于 min 取 min，大于 max 取 max，区间内保持不变。\n"
                "Opset 版本差异提示：Opset 6 及更早版本中 min/max 是算子属性；从 Opset 11 开始，min 和 max 改为可选的标量输入张量（可省略其中一个表示单侧裁剪）。"
            ),
            formulas_latex=[r"Y[i] = \min(\max(X[i], \text{min}), \text{max})"],
            shape_derivation_zh=f"input {in_td.shape}, min={min_v}, max={max_v} → output {out_td.shape}",
            dtype_rules_zh=f"输入、min、max 和输出需具备兼容数值类型（当前 {in_td.dtype}）。",
            param_stats=ParamStats(input_elements=in_td.size, output_elements=out_td.size, trainable_params=0, estimated_macs=in_td.size * 2),
            code_numpy=f"import numpy as np\ny = np.clip(x, {min_v}, {max_v})",
            code_pytorch=f"import torch\ny = torch.clamp(x, min={min_v}, max={max_v})",
            code_cpp=f"y[i] = std::min(std::max(x[i], min_val), max_val);",
            onnx_doc_url="https://onnx.ai/onnx/operators/onnx__Clip.html",
            deployment_notes_zh=(
                "端侧部署提示（RK3588 / RK1820）：\n"
                "1. Clip(0, 6)（即 ReLU6）常在量化友好模型中出现，能直接与前置 Conv 融合为激活函数。\n"
                "2. 非 [0, +∞) 的对称裁剪常用于抑制异常激活峰值，改善 INT8 量化动态范围。"
            ),
        )

    def adapt_from_node(self, node_detail: NodeDetailDTO) -> TeachingAdaptationDTO:
        mn, mx = -4.0, 5.0
        for a in node_detail.attributes:
            if a.name == "min" and a.value is not None:
                mn = float(a.value)
            if a.name == "max" and a.value is not None:
                mx = float(a.value)
        if len(node_detail.inputs) >= 2 and node_detail.inputs[1].preview_values:
            mn = float(node_detail.inputs[1].preview_values[0])
        if len(node_detail.inputs) >= 3 and node_detail.inputs[2].preview_values:
            mx = float(node_detail.inputs[2].preview_values[0])
        if mn > mx:
            mn, mx = -4.0, 5.0

        span = max(mx - mn, 1.0)
        vals = np.linspace(mn - 0.3 * span, mx + 0.3 * span, 8, dtype=np.float32).round(2).reshape(2, 4)
        sim = self.simulate(
            inputs=[
                ndarray_to_tensor_data("input", vals, "FLOAT", "input"),
                ndarray_to_tensor_data("min", np.array(mn, dtype=np.float32), "FLOAT", "input"),
                ndarray_to_tensor_data("max", np.array(mx, dtype=np.float32), "FLOAT", "input"),
            ],
            opset=node_detail.opset,
        )
        orig = node_detail.inputs[0].shape if node_detail.inputs else []
        subs = [TeachingSubstitution(item="输入形状", original=str(orig), adapted="[2, 4]", reason_zh=f"保留裁剪上下限 [{mn}, {mx}]，构造跨越上下边界的 8 个代表值。")]
        return TeachingAdaptationDTO(can_teach=True, can_preserve_semantics=True, reason_zh=f"已适配 Clip 区间 [{mn}, {mx}]。", downscaled=True, substitutions=subs, simulation=sim)
