"""Dedicated multi-stage Softmax, LogSoftmax, and Hardmax operators."""

from __future__ import annotations

from typing import Any
import numpy as np

from ..core.registry import register_operator_instance
from ..core.tensor_utils import (
    MAX_ANIMATION_STEPS,
    clean_scalar,
    compute_linear_index,
    coords_from_linear,
    ndarray_to_tensor_data,
    tensor_data_to_ndarray,
    trace_key,
)
from ..core.types import (
    AnimationStep,
    AttrSchema,
    ExplainPayload,
    FieldError,
    OperatorMetadata,
    ParamStats,
    PartialCalcItem,
    PresetInfo,
    StepHighlight,
    StepWrite,
    TensorData,
    TraceEntry,
    TraceMap,
    TraceRef,
    ValidationResult,
)
from .base import BaseOperator


class SoftmaxFamilyOperator(BaseOperator):
    def __init__(self, op_type: str):
        self.op_type = op_type

    def metadata(self) -> OperatorMetadata:
        names = {
            "Softmax": ("归一化指数分布", ["softmax", "概率分布", "注意力归一化"], "沿指定 axis 分组：减最大值防溢出 → 求 e^(x-m) → 分母求和 → 归一化输出概率分布。"),
            "LogSoftmax": ("对数 Softmax", ["logsoftmax", "对数概率"], "沿指定 axis 计算 ln(Softmax(x)) = (x - m) - ln(Σe^(x-m))，避免先求概率再取对数的下溢。"),
            "Hardmax": ("硬最大值独热化", ["hardmax"], "沿指定 axis 保留最大元素位置为 1（出现并列时取首次出现位置），其余位置置 0。"),
        }
        zh, aliases, summ = names[self.op_type]
        return OperatorMetadata(
            op_type=self.op_type,
            zh_name=zh,
            aliases=aliases,
            categories=["激活", "Transformer 相关"] if self.op_type == "Softmax" else ["激活"],
            summary_zh=summ,
            support_status="demo",
            default_opset=13,
            min_opset=1,
            attr_schemas=[AttrSchema(name="axis", type="int", default=-1, description_zh="执行归一化的维度轴（Opset 13+ 默认 -1 即最后一维）。")],
            presets=[
                PresetInfo(id="logits_2x4", name_zh="二行四类 Logits [2,4], axis=-1", description_zh="直观展示负值/大值输入经过数值稳定化后的概率分布。"),
            ],
            supports_bias=False,
            view_hints={"primary_view": "softmax_stages", "supports_bidirectional_trace": True},
        )

    def default_inputs(self, preset_id: str | None = None) -> tuple[list[TensorData], dict[str, Any], int]:
        x = np.array([[1.0, 2.0, 5.0, 0.5], [-1.0, 0.0, 0.0, 2.0]], dtype=np.float32)
        return [ndarray_to_tensor_data("input", x, "FLOAT", "input", "原始 Logits 输入")], {"axis": -1}, 13

    def validate(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ValidationResult:
        if not inputs or len(inputs[0].shape) == 0:
            return ValidationResult(valid=False, errors=[FieldError(field="inputs.input", message_zh=f"{self.op_type} 要求至少 1D 浮点张量。")])
        rank = len(inputs[0].shape)
        ax = int(attrs.get("axis", -1))
        if ax < -rank or ax >= rank:
            return ValidationResult(valid=False, errors=[FieldError(field="attrs.axis", message_zh=f"axis={ax} 越界，合法范围为 [-{rank}, {rank - 1}]。")])
        return ValidationResult(valid=True)

    def infer_shape(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> dict[str, Any]:
        s = inputs[0].shape
        return {"output_shapes": [s], "derivation_zh": f"沿着 axis={attrs.get('axis', -1)} 分组归一化，输出形状保持 {s}。"}

    def compute(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> list[TensorData]:
        x = tensor_data_to_ndarray(inputs[0]).astype(np.float64)
        ax = int(attrs.get("axis", -1))
        if ax < 0:
            ax += x.ndim
        if self.op_type == "Hardmax":
            idx = np.argmax(x, axis=ax)
            out = np.zeros_like(x)
            for c in np.ndindex(*idx.shape):
                oc = list(c)
                oc.insert(ax, int(idx[c]))
                out[tuple(oc)] = 1.0
            return [ndarray_to_tensor_data("output", out, inputs[0].dtype, "output")]

        m = np.max(x, axis=ax, keepdims=True)
        shifted = x - m
        exp_x = np.exp(shifted)
        sum_exp = np.sum(exp_x, axis=ax, keepdims=True)
        if self.op_type == "Softmax":
            out = exp_x / sum_exp
        else:
            out = shifted - np.log(sum_exp)
        return [ndarray_to_tensor_data("output", out, inputs[0].dtype, "output")]

    def generate_steps(self, inputs: list[TensorData], outputs: list[TensorData], attrs: dict[str, Any], opset: int):
        in_td, out_td = inputs[0], outputs[0]
        x = tensor_data_to_ndarray(in_td).astype(np.float64)
        y = tensor_data_to_ndarray(out_td).astype(np.float64)
        ax = int(attrs.get("axis", -1))
        if ax < 0:
            ax += x.ndim

        m = np.max(x, axis=ax, keepdims=True)
        exp_x = np.exp(x - m) if self.op_type != "Hardmax" else (x == m).astype(np.float64)
        sum_exp = np.sum(exp_x, axis=ax, keepdims=True)
        inter_td = ndarray_to_tensor_data("ShiftedExp", exp_x, in_td.dtype, "intermediate", "中间结果 exp(x - max)" if self.op_type != "Hardmax" else "最大值掩码")

        steps: list[AnimationStep] = []
        trace_entries: dict[str, TraceEntry] = {}
        outer_shape = [d for i, d in enumerate(in_td.shape) if i != ax]

        for g_idx, outer_c in enumerate(np.ndindex(*outer_shape) if outer_shape else [()]):
            axis_len = in_td.shape[ax]
            fiber_coords = []
            for k in range(axis_len):
                c = list(outer_c)
                c.insert(ax, k)
                fiber_coords.append(c)

            vals = [clean_scalar(x[tuple(c)], in_td.dtype) for c in fiber_coords]
            max_v = max(vals)
            max_k = vals.index(max_v)

            # Stage 1: Find Max
            hl1 = [StepHighlight(tensor_id="input", coords=c, linear_index=compute_linear_index(c, in_td.shape), role="input", group_id="out" if k == max_k else "g0", label="MAX" if k == max_k else f"#{k}", value=vals[k]) for k, c in enumerate(fiber_coords)]
            if len(steps) < MAX_ANIMATION_STEPS:
                steps.append(
                    AnimationStep(
                        index=len(steps),
                        title_zh=f"组 {g_idx} 阶段一：求组内最大值 m = {max_v}",
                        description_zh=f"沿 axis={ax} 提取第 {g_idx} 组（{vals}），找到最大值 m={max_v}（位置 {max_k}），用于防止指数上溢。",
                        formula_latex=rf"m = \max({', '.join(str(v) for v in vals)}) = {max_v}",
                        highlights=hl1,
                        writes=[],
                        extra={"bar_chart": [{"label": f"k={k}", "value": float(vals[k]), "highlight": k == max_k} for k in range(axis_len)], "bar_title": "原始 Logits 分布"},
                    )
                )

            if self.op_type != "Hardmax":
                # Stage 2: Shifted Exp & Sum
                exp_vals = [clean_scalar(exp_x[tuple(c)], in_td.dtype) for c in fiber_coords]
                sum_v = round(sum(float(v) for v in exp_vals), 5)
                hl2 = list(hl1)
                wr2 = []
                partials2 = []
                running = 0.0
                for k, c in enumerate(fiber_coords):
                    lin = compute_linear_index(c, in_td.shape)
                    running += float(exp_vals[k])
                    hl2.append(StepHighlight(tensor_id="ShiftedExp", coords=c, linear_index=lin, role="intermediate", group_id="g1", label=f"e^{k}", value=exp_vals[k]))
                    wr2.append(StepWrite(tensor_id="ShiftedExp", coords=c, linear_index=lin, value=exp_vals[k], mode="set", group_id="g1", label=f"e^{k}"))
                    partials2.append(PartialCalcItem(label=f"exp({vals[k]} - {max_v})", input_coords=c, input_val=vals[k], product=exp_vals[k], running_sum=round(running, 5)))
                if len(steps) < MAX_ANIMATION_STEPS:
                    steps.append(
                        AnimationStep(
                            index=len(steps),
                            title_zh=f"组 {g_idx} 阶段二：减最大值求指数并求和 S = {sum_v}",
                            description_zh=f"计算 e^(x - {max_v}) 写入中间张量 ShiftedExp，并累加归一化分母 S = {sum_v}。",
                            formula_latex=rf"S = \sum_k e^{{x_k - {max_v}}} = {sum_v}",
                            highlights=hl2,
                            writes=wr2,
                            partial_calcs=partials2,
                            extra={"bar_chart": [{"label": f"k={k}", "value": float(exp_vals[k]), "highlight": False} for k in range(axis_len)], "bar_title": "Shifted Exp 分布"},
                        )
                    )

            # Stage 3: Normalize & write output
            out_vals = [clean_scalar(y[tuple(c)], out_td.dtype) for c in fiber_coords]
            hl3 = []
            wr3 = []
            for k, c in enumerate(fiber_coords):
                lin = compute_linear_index(c, out_td.shape)
                hl3.append(StepHighlight(tensor_id="ShiftedExp", coords=c, linear_index=lin, role="intermediate", group_id=f"g{k%4}", label=f"#{k}", value=clean_scalar(exp_x[tuple(c)], in_td.dtype)))
                hl3.append(StepHighlight(tensor_id="output", coords=c, linear_index=lin, role="output", group_id=f"g{k%4}", label=f"#{k}", value=out_vals[k]))
                wr3.append(StepWrite(tensor_id="output", coords=c, linear_index=lin, value=out_vals[k], mode="set", group_id=f"g{k%4}", label=f"#{k}"))
                trace_entries[trace_key("output", c)] = TraceEntry(
                    key=trace_key("output", c), tensor_id="output", coords=c, linear_index=lin, value=out_vals[k],
                    sources=[TraceRef(tensor_id="input", coords=fc, linear_index=compute_linear_index(fc, in_td.shape), value=vals[fk], role="input") for fk, fc in enumerate(fiber_coords)],
                    formula_zh=f"output{c} = {out_vals[k]} (组内分母与全部 {axis_len} 项相关)",
                )
            if len(steps) < MAX_ANIMATION_STEPS:
                steps.append(
                    AnimationStep(
                        index=len(steps),
                        title_zh=f"组 {g_idx} 阶段三：归一化输出概率分布",
                        description_zh=f"写入输出第 {g_idx} 组结果：{out_vals}" + ("（各项之和 = 1）" if self.op_type == "Softmax" else ""),
                        formula_latex=rf"Y = {out_vals}",
                        highlights=hl3,
                        writes=wr3,
                        extra={"bar_chart": [{"label": f"k={k}", "value": float(out_vals[k]), "highlight": k == max_k} for k in range(axis_len)], "bar_title": f"{self.op_type} 最终输出分布"},
                    )
                )

        return steps, TraceMap(entries=trace_entries), False, "", {
            "total_steps_estimated": len(steps),
            "intermediate_tensors": [inter_td.model_dump()],
        }

    def explain(self, inputs: list[TensorData], outputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ExplainPayload:
        return ExplainPayload(
            principle_zh=(
                f"{self.op_type} 沿指定轴 axis={attrs.get('axis', -1)} 分组执行数值稳定计算：\n"
                "1. 先求组内最大值 m = max(x)；\n"
                "2. 计算平移指数 e^(x - m)（保证指数参数 ≤ 0，避免 FP16/FP32 上溢）；\n"
                "3. 沿轴累加分母 S = Σ e^(x - m) 并归一化输出。"
            ),
            formulas_latex=[r"\text{Softmax}(x_i) = \frac{e^{x_i - m}}{\sum_j e^{x_j - m}},\quad m = \max_j x_j"],
            shape_derivation_zh=f"input {inputs[0].shape} → output {outputs[0].shape}",
            dtype_rules_zh=f"输出 dtype={outputs[0].dtype}",
            param_stats=ParamStats(input_elements=inputs[0].size, output_elements=outputs[0].size, estimated_macs=outputs[0].size * 4),
            code_numpy="m = x.max(axis=axis, keepdims=True); e = np.exp(x - m); y = e / e.sum(axis=axis, keepdims=True)",
            code_pytorch="y = torch.softmax(x, dim=axis)",
            code_cpp="// 3-pass along axis: max -> sum(exp(x-m)) -> normalize",
            onnx_doc_url=f"https://onnx.ai/onnx/operators/onnx__{self.op_type}.html",
            deployment_notes_zh="RK3588 / RK1820 提示：注意 Softmax 在非最后一维上运行可能引入 Transpose 重排；注意力矩阵大尺寸 Softmax 对 FP16 动态范围敏感。",
        )


for _sm in ("Softmax", "LogSoftmax", "Hardmax"):
    register_operator_instance(SoftmaxFamilyOperator(_sm))
