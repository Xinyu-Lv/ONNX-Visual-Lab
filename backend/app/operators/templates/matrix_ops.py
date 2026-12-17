"""Template 8: Matrix operations (Gemm, Einsum, MatMulInteger, Det)."""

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


class MatrixOpTemplate(BaseOperator):
    def __init__(self, op_type: str, zh_name: str, aliases: list[str], summary_zh: str, default_opset: int = 13, attr_schemas: list[AttrSchema] | None = None):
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
            categories=["矩阵"],
            summary_zh=self.summary_zh,
            support_status="demo",
            default_opset=self.default_opset,
            min_opset=1,
            attr_schemas=self.attr_schemas,
            presets=[PresetInfo(id="default", name_zh="标准矩阵示例", description_zh=self.summary_zh)],
            supports_bias=False,
            view_hints={"primary_view": "matmul_grid", "supports_bidirectional_trace": True},
        )

    def default_inputs(self, preset_id: str | None = None) -> tuple[list[TensorData], dict[str, Any], int]:
        op = self.op_type
        if op == "Gemm":
            a = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
            b = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, -1.0]], dtype=np.float32)
            c = np.array([[10.0, -5.0]], dtype=np.float32)
            return [
                ndarray_to_tensor_data("A", a, "FLOAT", "input"),
                ndarray_to_tensor_data("B", b, "FLOAT", "weight"),
                ndarray_to_tensor_data("C", c, "FLOAT", "bias"),
            ], {"alpha": 1.0, "beta": 1.0, "transA": 0, "transB": 0}, 13
        if op == "Einsum":
            x0 = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
            x1 = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
            return [ndarray_to_tensor_data("X0", x0, "FLOAT", "input"), ndarray_to_tensor_data("X1", x1, "FLOAT", "input")], {"equation": "ij,jk->ik"}, 12
        if op == "MatMulInteger":
            a = np.array([[10, 20, 30], [40, 50, 60]], dtype=np.uint8)
            b = np.array([[1, 2], [3, 4], [5, 6]], dtype=np.uint8)
            azp = np.array(10, dtype=np.uint8)
            bzp = np.array(2, dtype=np.uint8)
            return [
                ndarray_to_tensor_data("A", a, "UINT8", "input"),
                ndarray_to_tensor_data("B", b, "UINT8", "weight"),
                ndarray_to_tensor_data("a_zero_point", azp, "UINT8", "bias"),
                ndarray_to_tensor_data("b_zero_point", bzp, "UINT8", "bias"),
            ], {}, 10
        if op == "Det":
            x = np.array([[3.0, 1.0], [2.0, 4.0]], dtype=np.float32)
            return [ndarray_to_tensor_data("X", x, "FLOAT", "input")], {}, 11
        return [], {}, self.default_opset

    def validate(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ValidationResult:
        errors: list[FieldError] = []
        op = self.op_type
        if op == "Gemm":
            if len(inputs) < 2:
                return ValidationResult(valid=False, errors=[FieldError(field="inputs", message_zh="Gemm 至少需要 A 和 B。")])
            a_s, b_s = inputs[0].shape, inputs[1].shape
            if len(a_s) != 2 or len(b_s) != 2:
                errors.append(FieldError(field="inputs", message_zh="ONNX Gemm 仅支持严格二维矩阵 A 和 B。"))
            else:
                ta, tb = int(attrs.get("transA", 0)), int(attrs.get("transB", 0))
                k_a = a_s[0] if ta else a_s[1]
                k_b = b_s[1] if tb else b_s[0]
                if k_a != k_b:
                    errors.append(FieldError(field="inputs.B.shape", message_zh=f"转置后内维不匹配：A' 内维={k_a}，B' 内维={k_b}。"))
        elif op == "Einsum":
            eq = str(attrs.get("equation", ""))
            try:
                np.einsum(eq, *[tensor_data_to_ndarray(t) for t in inputs])
            except Exception as exc:
                errors.append(FieldError(field="attrs.equation", message_zh=f"Einsum 下标方程 '{eq}' 与输入形状不匹配：{exc}"))
        elif op == "MatMulInteger":
            if len(inputs) < 2:
                return ValidationResult(valid=False, errors=[FieldError(field="inputs", message_zh="MatMulInteger 需要 A 和 B。")])
            if inputs[0].shape[-1] != inputs[1].shape[-2]:
                errors.append(FieldError(field="inputs.B.shape", message_zh=f"内维不匹配：{inputs[0].shape[-1]} != {inputs[1].shape[-2]}。"))
        elif op == "Det":
            s = inputs[0].shape
            if len(s) < 2 or s[-1] != s[-2]:
                errors.append(FieldError(field="inputs.X.shape", message_zh=f"Det 要求最后两维相等的方阵，当前为 {s}。"))
        return ValidationResult(valid=len(errors) == 0, errors=errors)

    def infer_shape(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> dict[str, Any]:
        outs = self.compute(inputs, attrs, opset)
        return {"output_shapes": [outs[0].shape], "derivation_zh": f"{self.op_type} → {outs[0].shape} ({outs[0].dtype})。"}

    def compute(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> list[TensorData]:
        op = self.op_type
        if op == "Gemm":
            a = tensor_data_to_ndarray(inputs[0]).astype(np.float64)
            b = tensor_data_to_ndarray(inputs[1]).astype(np.float64)
            if int(attrs.get("transA", 0)):
                a = a.T
            if int(attrs.get("transB", 0)):
                b = b.T
            alpha = float(attrs.get("alpha", 1.0))
            beta = float(attrs.get("beta", 1.0))
            y = alpha * (a @ b)
            if len(inputs) >= 3 and inputs[2] is not None:
                c = tensor_data_to_ndarray(inputs[2]).astype(np.float64)
                y = y + beta * c
            return [ndarray_to_tensor_data("Y", y, inputs[0].dtype, "output")]
        if op == "Einsum":
            eq = str(attrs.get("equation", "ij,jk->ik"))
            arrs = [tensor_data_to_ndarray(t) for t in inputs]
            y = np.einsum(eq, *arrs)
            return [ndarray_to_tensor_data("Output", y, inputs[0].dtype, "output")]
        if op == "MatMulInteger":
            a = tensor_data_to_ndarray(inputs[0]).astype(np.int32)
            b = tensor_data_to_ndarray(inputs[1]).astype(np.int32)
            if len(inputs) >= 3 and inputs[2] is not None:
                a = a - tensor_data_to_ndarray(inputs[2]).astype(np.int32)
            if len(inputs) >= 4 and inputs[3] is not None:
                b = b - tensor_data_to_ndarray(inputs[3]).astype(np.int32)
            y = np.matmul(a, b).astype(np.int32)
            return [ndarray_to_tensor_data("Y", y, "INT32", "output")]
        if op == "Det":
            x = tensor_data_to_ndarray(inputs[0]).astype(np.float64)
            y = np.linalg.det(x)
            return [ndarray_to_tensor_data("Y", np.asarray(y), inputs[0].dtype, "output")]
        return []

    def generate_steps(self, inputs: list[TensorData], outputs: list[TensorData], attrs: dict[str, Any], opset: int):
        op = self.op_type
        out_td = outputs[0]
        out_arr = tensor_data_to_ndarray(out_td)
        steps: list[AnimationStep] = []
        trace_entries: dict[str, TraceEntry] = {}

        if op in ("Gemm", "MatMulInteger"):
            a_td, b_td = inputs[0], inputs[1]
            a_arr = tensor_data_to_ndarray(a_td)
            b_arr = tensor_data_to_ndarray(b_td)
            ta = int(attrs.get("transA", 0)) if op == "Gemm" else 0
            tb = int(attrs.get("transB", 0)) if op == "Gemm" else 0
            alpha = float(attrs.get("alpha", 1.0)) if op == "Gemm" else 1.0
            beta = float(attrs.get("beta", 1.0)) if op == "Gemm" else 0.0
            azp = int(inputs[2].flat[0]) if (op == "MatMulInteger" and len(inputs) >= 3 and inputs[2] is not None) else 0
            bzp = int(inputs[3].flat[0]) if (op == "MatMulInteger" and len(inputs) >= 4 and inputs[3] is not None) else 0
            c_td = inputs[2] if (op == "Gemm" and len(inputs) >= 3 and inputs[2] is not None) else None
            c_arr = tensor_data_to_ndarray(c_td) if c_td else None

            m, n = out_td.shape
            k_len = a_arr.shape[0] if ta else a_arr.shape[1]
            for i in range(m):
                for j in range(n):
                    lin = i * n + j
                    ov = clean_scalar(out_arr[i, j], out_td.dtype)
                    hl = []
                    partials = []
                    sources = []
                    running = 0.0
                    for k in range(k_len):
                        ac = [k, i] if ta else [i, k]
                        bc = [j, k] if tb else [k, j]
                        av = clean_scalar(a_arr[tuple(ac)], a_td.dtype)
                        bv = clean_scalar(b_arr[tuple(bc)], b_td.dtype)
                        prod = (float(av) - azp) * (float(bv) - bzp) * alpha
                        running += prod
                        gid = f"g{k % 4}"
                        hl.append(StepHighlight(tensor_id="A", coords=ac, linear_index=compute_linear_index(ac, a_td.shape), role="input", group_id=gid, label=f"k{k}", value=av))
                        hl.append(StepHighlight(tensor_id="B", coords=bc, linear_index=compute_linear_index(bc, b_td.shape), role="weight", group_id=gid, label=f"k{k}", value=bv))
                        sources.append(TraceRef(tensor_id="A", coords=ac, linear_index=compute_linear_index(ac, a_td.shape), value=av, role="input"))
                        sources.append(TraceRef(tensor_id="B", coords=bc, linear_index=compute_linear_index(bc, b_td.shape), value=bv, role="weight"))
                        partials.append(PartialCalcItem(label=f"k={k}", input_coords=ac, input_val=float(av) - azp, weight_coords=bc, weight_val=float(bv) - bzp, product=clean_scalar(prod, out_td.dtype), running_sum=clean_scalar(running, out_td.dtype)))

                    if c_arr is not None and c_td is not None:
                        cc = [0 if c_td.shape[0] == 1 else i, 0 if c_td.shape[1] == 1 else j] if c_arr.ndim == 2 else [j if c_arr.ndim == 1 else 0]
                        cv = clean_scalar(c_arr[tuple(cc)] if cc else c_arr.item(), c_td.dtype)
                        running += beta * float(cv)
                        hl.append(StepHighlight(tensor_id="C", coords=cc, linear_index=compute_linear_index(cc, c_td.shape), role="bias", group_id="bias", label="Bias", value=cv))
                        partials.append(PartialCalcItem(label=f"+ β·C{cc}", weight_val=cv, product=clean_scalar(beta * float(cv), out_td.dtype), running_sum=ov))

                    hl.append(StepHighlight(tensor_id="Y", coords=[i, j], linear_index=lin, role="output", group_id="out", label="输出", value=ov))
                    trace_entries[trace_key("Y", [i, j])] = TraceEntry(key=trace_key("Y", [i, j]), tensor_id="Y", coords=[i, j], linear_index=lin, value=ov, sources=sources, formula_zh=f"Y[{i},{j}] = {ov}")
                    if len(steps) < MAX_ANIMATION_STEPS:
                        steps.append(
                            AnimationStep(
                                index=len(steps),
                                title_zh=f"计算 Y[{i},{j}] = {ov}",
                                description_zh=f"{op} 第 {i} 行 × 第 {j} 列乘累加结果 = {ov}。",
                                formula_latex=rf"Y[{i},{j}] = {ov}",
                                highlights=hl,
                                writes=[StepWrite(tensor_id="Y", coords=[i, j], linear_index=lin, value=ov, mode="set", group_id="out", label="输出")],
                                partial_calcs=partials,
                            )
                        )
            return steps, TraceMap(entries=trace_entries), False, "", {"total_steps_estimated": m * n}

        # Einsum or Det
        for lin in range(out_td.size):
            oc = coords_from_linear(lin, out_td.shape)
            ov = clean_scalar(out_arr[tuple(oc)] if oc else out_arr.item(), out_td.dtype)
            hl = [StepHighlight(tensor_id=out_td.name, coords=oc, linear_index=lin, role="output", group_id="out", label=f"#{lin+1}", value=ov)]
            for td in inputs:
                for slin in range(min(td.size, 16)):
                    sc = coords_from_linear(slin, td.shape)
                    hl.append(StepHighlight(tensor_id=td.name, coords=sc, linear_index=slin, role=td.role, group_id=f"g{lin%4}", label="参与", value=td.flat[slin]))
            steps.append(
                AnimationStep(
                    index=lin,
                    title_zh=f"计算 {out_td.name}{oc} = {ov}",
                    description_zh=f"按 {op} 规则缩并/求行列式得到 {ov}。",
                    formula_latex=rf"{out_td.name}{oc} = {ov}",
                    highlights=hl,
                    writes=[StepWrite(tensor_id=out_td.name, coords=oc, linear_index=lin, value=ov, mode="set", group_id="out", label="输出")],
                )
            )
        return steps, TraceMap(entries=trace_entries), False, "", {"total_steps_estimated": out_td.size}

    def explain(self, inputs: list[TensorData], outputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ExplainPayload:
        return ExplainPayload(
            principle_zh=f"{self.zh_name}（{self.op_type}）：{self.summary_zh}",
            formulas_latex=[r"Y = \alpha A' B' + \beta C" if self.op_type == "Gemm" else rf"\text{{{self.op_type}}}"],
            shape_derivation_zh=f"{[i.shape for i in inputs]} → {outputs[0].shape}",
            dtype_rules_zh=f"输出 dtype: {outputs[0].dtype}",
            param_stats=ParamStats(input_elements=sum(i.size for i in inputs), output_elements=outputs[0].size),
            code_numpy=f"# {self.op_type}",
            code_pytorch=f"# {self.op_type}",
            code_cpp=f"// {self.op_type}",
            onnx_doc_url=f"https://onnx.ai/onnx/operators/onnx__{self.op_type}.html",
            deployment_notes_zh="Gemm 通常映射为 NPU 的全连接/1×1 Conv 乘加阵列；MatMulInteger 是整数推理常见底层原语。",
        )


for _m_spec in [
    ("Gemm", "通用矩阵乘加（全连接）", ["gemm", "linear", "fc", "全连接"], "计算 α·A'·B' + β·C，支持矩阵转置标志 transA/transB 与偏置广播。", 13, [
        AttrSchema(name="alpha", type="float", default=1.0, description_zh="矩阵乘缩放系数 α。"),
        AttrSchema(name="beta", type="float", default=1.0, description_zh="偏置 C 缩放系数 β。"),
        AttrSchema(name="transA", type="int", default=0, options=[0, 1], description_zh="是否转置 A。"),
        AttrSchema(name="transB", type="int", default=0, options=[0, 1], description_zh="是否转置 B。"),
    ]),
    ("Einsum", "爱因斯坦求和", ["einsum", "缩并"], "根据下标方程如 ij,jk->ik 统一表达转置、内积与高维张量缩并。", 12, [
        AttrSchema(name="equation", type="string", default="ij,jk->ik", description_zh="爱因斯坦下标方程。"),
    ]),
    ("MatMulInteger", "整数矩阵乘法", ["matmulinteger", "int8矩阵乘"], "执行带 zero_point 偏移的 INT8/UINT8 整数矩阵乘并输出 INT32 累加结果。", 10, []),
    ("Det", "矩阵行列式", ["det", "行列式"], "计算末尾二维方阵的行列式值。", 11, []),
]:
    register_operator_instance(MatrixOpTemplate(*_m_spec))
