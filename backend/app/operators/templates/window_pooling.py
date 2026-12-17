"""Template 9: Sliding window pooling and integer convolution operators."""

from __future__ import annotations

from typing import Any
import numpy as np

from ...core.registry import register_operator_instance
from ...core.tensor_utils import (
    MAX_ANIMATION_STEPS,
    clean_scalar,
    compute_linear_index,
    ndarray_to_tensor_data,
    tensor_data_to_ndarray,
    trace_key,
)
from ...core.types import (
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
from ..base import BaseOperator


class WindowPoolTemplate(BaseOperator):
    def __init__(self, op_type: str, zh_name: str, aliases: list[str], summary_zh: str, default_opset: int = 19, attr_schemas: list[AttrSchema] | None = None):
        self.op_type = op_type
        self.zh_name = zh_name
        self.aliases = aliases
        self.summary_zh = summary_zh
        self.default_opset = default_opset
        self.attr_schemas = attr_schemas or []

    def metadata(self) -> OperatorMetadata:
        return OperatorMetadata(
            op_type=self.op_type,
            zh_name=self.zh_name,
            aliases=self.aliases,
            categories=["卷积与池化"],
            summary_zh=self.summary_zh,
            support_status="demo",
            default_opset=self.default_opset,
            min_opset=1,
            attr_schemas=self.attr_schemas,
            presets=[PresetInfo(id="default", name_zh="标准 4×4 特征图示例", description_zh=self.summary_zh)],
            supports_bias=False,
            view_hints={"primary_view": "conv_sliding", "supports_bidirectional_trace": True},
        )

    def default_inputs(self, preset_id: str | None = None) -> tuple[list[TensorData], dict[str, Any], int]:
        op = self.op_type
        if op == "ConvInteger":
            x = np.arange(1, 17, dtype=np.uint8).reshape(1, 1, 4, 4)
            w = np.array([[[[1, 0, 1], [0, 1, 0], [1, 0, 1]]]], dtype=np.uint8)
            xzp = np.array(1, dtype=np.uint8)
            wzp = np.array(0, dtype=np.uint8)
            return [
                ndarray_to_tensor_data("x", x, "UINT8", "input"),
                ndarray_to_tensor_data("w", w, "UINT8", "weight"),
                ndarray_to_tensor_data("x_zero_point", xzp, "UINT8", "bias"),
                ndarray_to_tensor_data("w_zero_point", wzp, "UINT8", "bias"),
            ], {"strides": [1, 1], "pads": [0, 0, 0, 0], "dilations": [1, 1], "group": 1}, 10

        x = np.array([[[[1, 3, 2, 4], [5, 2, 8, 1], [0, 4, 6, 3], [2, 7, 1, 5]]]], dtype=np.float32)
        if op in ("MaxPool", "AveragePool", "LpPool"):
            attrs: dict[str, Any] = {"kernel_shape": [2, 2], "strides": [2, 2], "pads": [0, 0, 0, 0]}
            if op == "AveragePool":
                attrs["count_include_pad"] = 0
            if op == "LpPool":
                attrs["p"] = 2
            return [ndarray_to_tensor_data("X", x, "FLOAT", "input")], attrs, 19 if op in ("MaxPool", "AveragePool") else 18
        if op == "GlobalLpPool":
            return [ndarray_to_tensor_data("X", x, "FLOAT", "input")], {"p": 2}, 2
        return [ndarray_to_tensor_data("X", x, "FLOAT", "input")], {}, 1

    def validate(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ValidationResult:
        if not inputs or len(inputs[0].shape) != 4:
            return ValidationResult(valid=False, errors=[FieldError(field="inputs.X.shape", message_zh=f"{self.op_type} 教学演示要求 4D 输入 [N, C, H, W]。")])
        if self.op_type in ("MaxPool", "AveragePool", "LpPool"):
            ks = attrs.get("kernel_shape", [2, 2])
            st = attrs.get("strides", [1, 1])
            pads = attrs.get("pads", [0, 0, 0, 0])
            if len(ks) != 2 or any(int(k) < 1 for k in ks):
                return ValidationResult(valid=False, errors=[FieldError(field="attrs.kernel_shape", message_zh="kernel_shape 必须为 2 个正整数。")])
            if len(st) != 2 or any(int(s) < 1 for s in st):
                return ValidationResult(valid=False, errors=[FieldError(field="attrs.strides", message_zh="strides 必须为 2 个正整数。")])
            if len(pads) != 4 or any(int(p) < 0 for p in pads):
                return ValidationResult(valid=False, errors=[FieldError(field="attrs.pads", message_zh="pads 必须为 4 个非负整数。")])
        return ValidationResult(valid=True)

    def _run_window(self, inputs: list[TensorData], attrs: dict[str, Any]):
        op = self.op_type
        x_td = inputs[0]
        x_arr = tensor_data_to_ndarray(x_td).astype(np.float64)
        n, c, h_in, w_in = x_arr.shape

        if op == "ConvInteger":
            w_arr = tensor_data_to_ndarray(inputs[1]).astype(np.int32)
            xzp = int(inputs[2].flat[0]) if len(inputs) >= 3 and inputs[2] is not None else 0
            wzp = int(inputs[3].flat[0]) if len(inputs) >= 4 and inputs[3] is not None else 0
            xi = tensor_data_to_ndarray(x_td).astype(np.int32) - xzp
            wi = w_arr - wzp
            c_out, c_pg, kh, kw = wi.shape
            st = [int(v) for v in attrs.get("strides", [1, 1])]
            pads = [int(v) for v in attrs.get("pads", [0, 0, 0, 0])]
            h_out = (h_in + pads[0] + pads[2] - kh) // st[0] + 1
            w_out = (w_in + pads[1] + pads[3] - kw) // st[1] + 1
            out = np.zeros((n, c_out, h_out, w_out), dtype=np.int32)
            step_data = []
            for ni in range(n):
                for oc in range(c_out):
                    for ho in range(h_out):
                        for wo in range(w_out):
                            acc = 0
                            items = []
                            for icl in range(c_pg):
                                for r in range(kh):
                                    for col in range(kw):
                                        hi = ho * st[0] - pads[0] + r
                                        wi_c = wo * st[1] - pads[1] + col
                                        if 0 <= hi < h_in and 0 <= wi_c < w_in:
                                            xv = int(xi[ni, icl, hi, wi_c])
                                            wv = int(wi[oc, icl, r, col])
                                            acc += xv * wv
                                            items.append(([ni, icl, hi, wi_c], xv, [oc, icl, r, col], wv, acc))
                            out[ni, oc, ho, wo] = acc
                            step_data.append(([ni, oc, ho, wo], int(acc), items))
            return [ndarray_to_tensor_data("y", out, "INT32", "output")], step_data

        is_global = op.startswith("Global")
        ks = [h_in, w_in] if is_global else [int(v) for v in attrs.get("kernel_shape", [2, 2])]
        st = [1, 1] if is_global else [int(v) for v in attrs.get("strides", [1, 1])]
        pads = [0, 0, 0, 0] if is_global else [int(v) for v in attrs.get("pads", [0, 0, 0, 0])]
        p_val = int(attrs.get("p", 2))
        count_pad = bool(int(attrs.get("count_include_pad", 0)))

        h_out = 1 if is_global else (h_in + pads[0] + pads[2] - ks[0]) // st[0] + 1
        w_out = 1 if is_global else (w_in + pads[1] + pads[3] - ks[1]) // st[1] + 1
        out = np.zeros((n, c, h_out, w_out), dtype=np.float64)
        step_data = []

        for ni in range(n):
            for ci in range(c):
                for ho in range(h_out):
                    for wo in range(w_out):
                        vals: list[float] = []
                        coords_vals: list[tuple[list[int], float, bool]] = []
                        for kh_i in range(ks[0]):
                            for kw_i in range(ks[1]):
                                hi = ho * st[0] - pads[0] + kh_i
                                wi_c = wo * st[1] - pads[1] + kw_i
                                if 0 <= hi < h_in and 0 <= wi_c < w_in:
                                    v = float(x_arr[ni, ci, hi, wi_c])
                                    vals.append(v)
                                    coords_vals.append(([ni, ci, hi, wi_c], v, False))
                                else:
                                    coords_vals.append(([ni, ci, hi, wi_c], 0.0, True))
                                    if op in ("AveragePool", "LpPool") and count_pad:
                                        vals.append(0.0)
                        if "Max" in op:
                            res = float(np.max(vals))
                        elif "Average" in op:
                            res = float(np.mean(vals))
                        else:  # LpPool / GlobalLpPool
                            res = float(np.sum(np.abs(vals) ** p_val) ** (1.0 / p_val))
                        out[ni, ci, ho, wo] = res
                        step_data.append(([ni, ci, ho, wo], clean_scalar(res, x_td.dtype), coords_vals))

        return [ndarray_to_tensor_data("Y", out, x_td.dtype, "output")], step_data

    def infer_shape(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> dict[str, Any]:
        outs, _ = self._run_window(inputs, attrs)
        return {"output_shapes": [outs[0].shape], "derivation_zh": f"输入 {inputs[0].shape} → 滑动窗口输出 {outs[0].shape}。"}

    def compute(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> list[TensorData]:
        outs, _ = self._run_window(inputs, attrs)
        return outs

    def generate_steps(self, inputs: list[TensorData], outputs: list[TensorData], attrs: dict[str, Any], opset: int):
        _, step_data = self._run_window(inputs, attrs)
        out_td = outputs[0]
        x_td = inputs[0]
        steps: list[AnimationStep] = []
        trace_entries: dict[str, TraceEntry] = {}

        for idx, rec in enumerate(step_data):
            oc, val, items = rec
            olin = compute_linear_index(oc, out_td.shape)
            hl = [StepHighlight(tensor_id=out_td.name, coords=oc, linear_index=olin, role="output", group_id="out", label="输出", value=val)]
            partials = []
            sources = []
            if self.op_type == "ConvInteger":
                for ic, xv, wc, wv, acc in items:
                    hl.append(StepHighlight(tensor_id="x", coords=ic, linear_index=compute_linear_index(ic, x_td.shape), role="input", group_id="g0", label="x-zp", value=xv))
                    hl.append(StepHighlight(tensor_id="w", coords=wc, linear_index=compute_linear_index(wc, inputs[1].shape), role="weight", group_id="g0", label="w-zp", value=wv))
                    partials.append(PartialCalcItem(label=f"x{ic}·w{wc}", input_coords=ic, input_val=xv, weight_coords=wc, weight_val=wv, product=xv * wv, running_sum=acc))
                    sources.append(TraceRef(tensor_id="x", coords=ic, linear_index=compute_linear_index(ic, x_td.shape), value=xv, role="input"))
            else:
                for ic, v, is_pad in items:
                    if not is_pad:
                        ilin = compute_linear_index(ic, x_td.shape)
                        hl.append(StepHighlight(tensor_id="X", coords=ic, linear_index=ilin, role="input", group_id="g0", label="窗口", value=v))
                        sources.append(TraceRef(tensor_id="X", coords=ic, linear_index=ilin, value=v, role="input"))
                    partials.append(PartialCalcItem(label=f"X{ic}", input_coords=ic, input_val=v, is_padding=is_pad, running_sum=val))

            trace_entries[trace_key(out_td.name, oc)] = TraceEntry(key=trace_key(out_td.name, oc), tensor_id=out_td.name, coords=oc, linear_index=olin, value=val, sources=sources, formula_zh=f"{out_td.name}{oc} = {val}")
            if len(steps) < MAX_ANIMATION_STEPS:
                steps.append(
                    AnimationStep(
                        index=idx,
                        title_zh=f"窗口聚合 {out_td.name}{oc} = {val}",
                        description_zh=f"统计窗口内 {len(items)} 个感受野位置并写入 {out_td.name}{oc} = {val}。",
                        formula_latex=rf"{out_td.name}{oc} = {val}",
                        highlights=hl,
                        writes=[StepWrite(tensor_id=out_td.name, coords=oc, linear_index=olin, value=val, mode="set", group_id="out", label="输出")],
                        partial_calcs=partials[:32],
                    )
                )
        return steps, TraceMap(entries=trace_entries), False, "", {"total_steps_estimated": len(step_data)}

    def explain(self, inputs: list[TensorData], outputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ExplainPayload:
        return ExplainPayload(
            principle_zh=f"{self.zh_name}（{self.op_type}）：{self.summary_zh}",
            formulas_latex=[rf"Y = \text{{{self.op_type}}}(X)"],
            shape_derivation_zh=f"{inputs[0].shape} → {outputs[0].shape}",
            dtype_rules_zh=f"输出类型：{outputs[0].dtype}",
            param_stats=ParamStats(input_elements=inputs[0].size, output_elements=outputs[0].size),
            code_numpy=f"# Sliding window {self.op_type}",
            code_pytorch=f"# PyTorch {self.op_type}",
            code_cpp=f"// {self.op_type} window loop",
            onnx_doc_url=f"https://onnx.ai/onnx/operators/onnx__{self.op_type}.html",
            deployment_notes_zh="MaxPool / AveragePool / GlobalAveragePool 在 RKNN NPU 上原生支持且硬件效率高；LpPool 在端侧较少见可能会回退或拆分。",
        )


for _wp in [
    ("MaxPool", "最大池化", ["maxpool", "池化", "下采样"], "滑动窗口内取最大值进行空间下采样。", 19, [
        AttrSchema(name="kernel_shape", type="ints", default=[2, 2], description_zh="窗口高宽 [Kh, Kw]。"),
        AttrSchema(name="strides", type="ints", default=[2, 2], description_zh="步长 [sh, sw]。"),
        AttrSchema(name="pads", type="ints", default=[0, 0, 0, 0], description_zh="四边填充。"),
    ]),
    ("AveragePool", "平均池化", ["averagepool", "avgpool", "均值池化"], "滑动窗口内计算算术平均。", 19, [
        AttrSchema(name="kernel_shape", type="ints", default=[2, 2], description_zh="窗口高宽 [Kh, Kw]。"),
        AttrSchema(name="strides", type="ints", default=[2, 2], description_zh="步长 [sh, sw]。"),
        AttrSchema(name="pads", type="ints", default=[0, 0, 0, 0], description_zh="四边填充。"),
        AttrSchema(name="count_include_pad", type="int", default=0, options=[0, 1], description_zh="计算均值分母是否计入补零位置。"),
    ]),
    ("LpPool", "Lp 范数池化", ["lppool"], "窗口内计算 (Σ|x|^p)^(1/p)。", 18, [
        AttrSchema(name="kernel_shape", type="ints", default=[2, 2], description_zh="窗口高宽。"),
        AttrSchema(name="strides", type="ints", default=[2, 2], description_zh="步长。"),
        AttrSchema(name="pads", type="ints", default=[0, 0, 0, 0], description_zh="四边填充。"),
        AttrSchema(name="p", type="int", default=2, min_value=1, description_zh="Lp 范数阶数 p。"),
    ]),
    ("GlobalAveragePool", "全局平均池化", ["gap", "全局均值池化"], "对每个通道整个 H×W 空间求平均，输出 [N, C, 1, 1]。", 1, []),
    ("GlobalMaxPool", "全局最大池化", ["gmp", "全局最大池化"], "对每个通道整个 H×W 空间取最大值，输出 [N, C, 1, 1]。", 1, []),
    ("GlobalLpPool", "全局 Lp 池化", ["globallppool"], "对整个通道空间计算 Lp 范数，输出 [N, C, 1, 1]。", 2, [AttrSchema(name="p", type="int", default=2, min_value=1, description_zh="范数阶数 p。")]),
    ("ConvInteger", "整数卷积", ["convinteger", "int8卷积"], "带 x_zero_point 和 w_zero_point 的整数卷积，输出 INT32 累加结果。", 10, [
        AttrSchema(name="strides", type="ints", default=[1, 1], description_zh="步长。"),
        AttrSchema(name="pads", type="ints", default=[0, 0, 0, 0], description_zh="填充。"),
    ]),
]:
    register_operator_instance(WindowPoolTemplate(*_wp))
