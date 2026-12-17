"""Template 3: Variadic & ternary multi-input elementwise operators (Sum, Mean, Max, Min, Where)."""

from __future__ import annotations

from typing import Any
import numpy as np

from ...core.registry import register_operator_instance
from ...core.tensor_utils import (
    MAX_ANIMATION_STEPS,
    clean_scalar,
    compute_linear_index,
    coords_from_linear,
    ndarray_to_tensor_data,
    tensor_data_to_ndarray,
    trace_key,
)
from ...core.types import (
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
from ..base import BaseOperator
from .binary_elementwise import broadcast_shapes, map_broadcast_coords


def _multi_broadcast_shape(shapes: list[list[int]]) -> tuple[list[int] | None, str | None]:
    if not shapes:
        return None, "至少需要一个输入张量。"
    cur = list(shapes[0])
    for idx, s in enumerate(shapes[1:], start=1):
        nxt, err = broadcast_shapes(cur, s)
        if err:
            return None, f"第 {idx} 个输入形状 {s} 与前面形状 {cur} 无法广播：{err}"
        assert nxt is not None
        cur = nxt
    return cur, None


class VariadicElementwiseOperator(BaseOperator):
    def __init__(self, op_type: str, zh_name: str, aliases: list[str], categories: list[str], summary_zh: str, formula_latex: str):
        self.op_type = op_type
        self.zh_name = zh_name
        self.aliases = aliases
        self.categories = categories
        self.summary_zh = summary_zh
        self.formula_latex = formula_latex

    def metadata(self) -> OperatorMetadata:
        return OperatorMetadata(
            op_type=self.op_type,
            zh_name=self.zh_name,
            aliases=self.aliases,
            categories=self.categories,
            summary_zh=self.summary_zh,
            support_status="demo",
            default_opset=16,
            min_opset=1,
            attr_schemas=[],
            presets=[
                PresetInfo(
                    id="default",
                    name_zh="三输入多维广播示例" if self.op_type != "Where" else "条件选择 (condition, X, Y)",
                    description_zh=self.summary_zh,
                )
            ],
            supports_bias=False,
            view_hints={"primary_view": "variadic_elementwise", "supports_bidirectional_trace": True},
        )

    def default_inputs(self, preset_id: str | None = None) -> tuple[list[TensorData], dict[str, Any], int]:
        if self.op_type == "Where":
            cond = np.array([[True, False, True], [False, True, False]], dtype=np.bool_)
            x = np.array([[10.0, 20.0, 30.0], [40.0, 50.0, 60.0]], dtype=np.float32)
            y = np.array([[-1.0, -2.0, -3.0]], dtype=np.float32)  # broadcasts [1,3] -> [2,3]
            return (
                [
                    ndarray_to_tensor_data("condition", cond, "BOOL", "input", "布尔掩码条件"),
                    ndarray_to_tensor_data("X", x, "FLOAT", "input", "条件为 True 时的来源"),
                    ndarray_to_tensor_data("Y", y, "FLOAT", "input", "条件为 False 时的来源（支持广播）"),
                ],
                {},
                16,
            )

        x0 = np.array([[1.0, 4.0, -2.0], [5.0, 0.0, 3.0]], dtype=np.float32)
        x1 = np.array([[2.0, 1.0, 3.0], [-1.0, 6.0, 3.0]], dtype=np.float32)
        x2 = np.array([[0.0, 2.0, 1.0]], dtype=np.float32)  # broadcasts [1,3] -> [2,3]
        return (
            [
                ndarray_to_tensor_data("X0", x0, "FLOAT", "input", "第 1 个输入张量"),
                ndarray_to_tensor_data("X1", x1, "FLOAT", "input", "第 2 个输入张量"),
                ndarray_to_tensor_data("X2", x2, "FLOAT", "input", "第 3 个输入张量（支持广播）"),
            ],
            {},
            13,
        )

    def validate(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ValidationResult:
        errors: list[FieldError] = []
        if self.op_type == "Where":
            if len(inputs) != 3:
                return ValidationResult(valid=False, errors=[FieldError(field="inputs", message_zh="Where 需要 3 个输入：condition, X, Y。")])
            if inputs[0].dtype != "BOOL":
                errors.append(FieldError(field="inputs.condition.dtype", message_zh=f"condition 必须为 BOOL 类型，当前为 {inputs[0].dtype}。"))
            if inputs[1].dtype != inputs[2].dtype:
                errors.append(FieldError(field="inputs.Y.dtype", message_zh=f"X ({inputs[1].dtype}) 与 Y ({inputs[2].dtype}) 数据类型必须一致。"))
        else:
            if len(inputs) < 1:
                return ValidationResult(valid=False, errors=[FieldError(field="inputs", message_zh=f"{self.op_type} 至少需要 1 个输入。")])
            dtypes = {t.dtype for t in inputs}
            if len(dtypes) > 1:
                errors.append(FieldError(field="inputs", message_zh=f"所有输入 dtype 必须相同，当前包含：{', '.join(sorted(dtypes))}。"))
            if "BOOL" in dtypes:
                errors.append(FieldError(field="inputs", message_zh=f"{self.op_type} 不支持 BOOL 输入。"))

        _, err = _multi_broadcast_shape([t.shape for t in inputs])
        if err:
            errors.append(FieldError(field="inputs", message_zh=err))
        return ValidationResult(valid=len(errors) == 0, errors=errors)

    def infer_shape(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> dict[str, Any]:
        out_s, _ = _multi_broadcast_shape([t.shape for t in inputs])
        assert out_s is not None
        sep = " + " if self.op_type == "Sum" else ", "
        return {"output_shapes": [out_s], "derivation_zh": f"多输入广播合并：{sep.join(str(t.shape) for t in inputs)} → {out_s}。"}

    def compute(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> list[TensorData]:
        arrs = [tensor_data_to_ndarray(t) for t in inputs]
        if self.op_type == "Where":
            out = np.where(arrs[0], arrs[1], arrs[2])
            return [ndarray_to_tensor_data("output", out, inputs[1].dtype, "output", "条件选择输出")]

        out_s, _ = _multi_broadcast_shape([t.shape for t in inputs])
        assert out_s is not None
        b_arrs = [np.broadcast_to(a, out_s) for a in arrs]
        if self.op_type == "Sum":
            out = np.sum(b_arrs, axis=0)
        elif self.op_type == "Mean":
            out = np.mean(b_arrs, axis=0)
        elif self.op_type == "Max":
            out = np.maximum.reduce(b_arrs)
        else:  # Min
            out = np.minimum.reduce(b_arrs)
        return [ndarray_to_tensor_data("output", out.astype(arrs[0].dtype), inputs[0].dtype, "output", f"{self.zh_name}输出")]

    def generate_steps(
        self,
        inputs: list[TensorData],
        outputs: list[TensorData],
        attrs: dict[str, Any],
        opset: int,
    ) -> tuple[list[AnimationStep], TraceMap, bool, str, dict[str, Any]]:
        arrs = [tensor_data_to_ndarray(t) for t in inputs]
        out_td = outputs[0]
        out_arr = tensor_data_to_ndarray(out_td)
        total = out_td.size
        steps: list[AnimationStep] = []
        trace_entries: dict[str, TraceEntry] = {}
        in_targets: dict[str, list[TraceRef]] = {}
        truncated = False
        trunc_note = ""

        for lin in range(total):
            oc = coords_from_linear(lin, out_td.shape)
            ov = clean_scalar(out_arr[tuple(oc)] if oc else out_arr.item(), out_td.dtype)
            gid = f"g{lin % 4}"
            badge = f"#{lin + 1}"
            hl: list[StepHighlight] = []
            sources: list[TraceRef] = []
            vals_str: list[str] = []

            for idx, (td, arr) in enumerate(zip(inputs, arrs)):
                ic = map_broadcast_coords(oc, td.shape)
                iv = clean_scalar(arr[tuple(ic)] if ic else arr.item(), td.dtype)
                ilin = compute_linear_index(ic, td.shape)
                is_bc = ic != oc
                vals_str.append(f"{td.name}={iv}")
                hl.append(StepHighlight(tensor_id=td.name, coords=ic, linear_index=ilin, role="input", group_id=gid, label="广播" if is_bc else badge, value=iv))
                sources.append(TraceRef(tensor_id=td.name, coords=ic, linear_index=ilin, value=iv, role="input", note_zh="广播" if is_bc else "对应位置"))
                in_targets.setdefault(trace_key(td.name, ic), []).append(TraceRef(tensor_id="output", coords=oc, linear_index=lin, value=ov, role="output"))

            ok = trace_key("output", oc)
            trace_entries[ok] = TraceEntry(
                key=ok, tensor_id="output", coords=oc, linear_index=lin, value=ov,
                sources=sources,
                formula_zh=f"output{oc} = {self.op_type}({', '.join(vals_str)}) = {ov}",
            )

            if len(steps) < MAX_ANIMATION_STEPS:
                hl.append(StepHighlight(tensor_id="output", coords=oc, linear_index=lin, role="output", group_id=gid, label=badge, value=ov))
                if self.op_type == "Where":
                    cond_v = bool(sources[0].value)
                    chosen = f"X={sources[1].value}" if cond_v else f"Y={sources[2].value}"
                    desc = f"condition={cond_v}，因此从 {'X' if cond_v else 'Y'} 选取 {chosen} 写入 output{oc}。"
                    latex = rf"\text{{Where}}({cond_v}, {sources[1].value}, {sources[2].value}) = {ov}"
                else:
                    desc = f"汇总 {len(inputs)} 个输入在对应位置的值（{', '.join(vals_str)}），写入 output{oc}={ov}。"
                    latex = rf"\text{{{self.op_type}}}({', '.join(str(s.value) for s in sources)}) = {ov}"
                steps.append(
                    AnimationStep(
                        index=lin,
                        title_zh=f"计算 output{oc} = {ov}",
                        description_zh=desc,
                        formula_latex=latex,
                        highlights=hl,
                        writes=[StepWrite(tensor_id="output", coords=oc, linear_index=lin, value=ov, mode="set", group_id=gid, label=badge)],
                    )
                )
            else:
                truncated = True

        for ik, refs in in_targets.items():
            tname, cstr = ik.split(":")
            coords = [int(x) for x in cstr.split(",") if x != ""]
            td = next(t for t in inputs if t.name == tname)
            arr = tensor_data_to_ndarray(td)
            v = clean_scalar(arr[tuple(coords)] if coords else arr.item(), td.dtype)
            trace_entries[ik] = TraceEntry(key=ik, tensor_id=tname, coords=coords, linear_index=compute_linear_index(coords, td.shape), value=v, targets=refs, formula_zh=f"{tname}{coords}={v} 参与了 {len(refs)} 个输出计算。")

        if truncated:
            trunc_note = f"元素总数 {total} 超过 {MAX_ANIMATION_STEPS}，已截取前 {MAX_ANIMATION_STEPS} 步。"
        return steps, TraceMap(entries=trace_entries), truncated, trunc_note, {"total_steps_estimated": total}

    def explain(self, inputs: list[TensorData], outputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ExplainPayload:
        out_td = outputs[0]
        return ExplainPayload(
            principle_zh=f"{self.zh_name}（{self.op_type}）接收多个支持广播的输入张量，对每个输出坐标同步聚合或条件选择。",
            formulas_latex=[self.formula_latex],
            shape_derivation_zh=f"多输入广播 → {out_td.shape}",
            dtype_rules_zh=f"输出 dtype={out_td.dtype}。",
            param_stats=ParamStats(input_elements=sum(t.size for t in inputs), output_elements=out_td.size, trainable_params=0, estimated_macs=out_td.size),
            code_numpy=f"# Multi-input {self.op_type}",
            code_pytorch=f"# PyTorch {self.op_type}",
            code_cpp=f"// variadic {self.op_type}",
            onnx_doc_url=f"https://onnx.ai/onnx/operators/onnx__{self.op_type}.html",
            deployment_notes_zh="Where 常用于 Transformer 注意力掩码填充（-inf）及检测后处理条件过滤；多输入 Sum 常由分支残差结构产生。",
        )

    def adapt_from_node(self, node_detail: NodeDetailDTO) -> TeachingAdaptationDTO:
        def_in, _, _ = self.default_inputs()
        sim = self.simulate(inputs=def_in, opset=node_detail.opset)
        return TeachingAdaptationDTO(
            can_teach=True,
            can_preserve_semantics=True,
            reason_zh=f"已适配 {self.op_type} 多输入教学演示。",
            downscaled=True,
            substitutions=[TeachingSubstitution(item="多输入张量", original=str([i.shape for i in node_detail.inputs]), adapted=str([i.shape for i in def_in]), reason_zh="缩为 2×3 可交互广播示例。")],
            simulation=sim,
        )


for _args in [
    ("Sum", "多输入求和", ["sum", "多路相加"], ["基础数学"], "对任意多个支持广播的张量逐元素求和。", r"Y = \sum_{k=0}^{M-1} X_k"),
    ("Mean", "多输入求平均", ["mean", "多路均值"], ["基础数学"], "对多个支持广播的张量逐元素求算术平均值。", r"Y = \frac{1}{M}\sum_{k=0}^{M-1} X_k"),
    ("Max", "多输入最大值", ["max", "逐元素最大"], ["基础数学"], "逐元素取多个张量中的最大值。", r"Y = \max(X_0, X_1, \dots)"),
    ("Min", "多输入最小值", ["min", "逐元素最小"], ["基础数学"], "逐元素取多个张量中的最小值。", r"Y = \min(X_0, X_1, \dots)"),
    ("Where", "条件选择", ["where", "三目选择", "掩码选择"], ["比较与逻辑"], "根据布尔张量 condition 逐元素从 X（True）或 Y（False）选择输出。", r"Y[i] = \text{cond}[i] \;?\; X[i] : Y[i]"),
]:
    register_operator_instance(VariadicElementwiseOperator(*_args))
