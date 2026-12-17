"""Template 11: Quantization & CastLike operators."""

from __future__ import annotations

from typing import Any
import numpy as np

from ...core.registry import register_operator_instance
from ...core.tensor_utils import (
    DTYPE_BYTE_SIZE,
    MAX_ANIMATION_STEPS,
    clean_scalar,
    compute_linear_index,
    coords_from_linear,
    ndarray_to_tensor_data,
    np_dtype_of,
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


def _qrange(dtype: str) -> tuple[int, int]:
    if dtype == "INT8":
        return -128, 127
    if dtype == "UINT8":
        return 0, 255
    if dtype == "INT16":
        return -32768, 32767
    if dtype == "UINT16":
        return 0, 65535
    return 0, 255


class QuantCastOperator(BaseOperator):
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
            categories=["类型与量化"],
            summary_zh=self.summary_zh,
            support_status="demo",
            default_opset=self.default_opset,
            min_opset=1,
            attr_schemas=self.attr_schemas,
            presets=[PresetInfo(id="default", name_zh="标准量化/类型演示", description_zh=self.summary_zh)],
            supports_bias=False,
            view_hints={"primary_view": "cast_diff", "supports_bidirectional_trace": True},
        )

    def default_inputs(self, preset_id: str | None = None) -> tuple[list[TensorData], dict[str, Any], int]:
        op = self.op_type
        if op == "QuantizeLinear":
            x = np.array([[-1.2, -0.5, 0.0], [0.4, 1.0, 2.5]], dtype=np.float32)
            sc = np.array(0.02, dtype=np.float32)
            zp = np.array(0, dtype=np.int8)
            return [
                ndarray_to_tensor_data("x", x, "FLOAT", "input"),
                ndarray_to_tensor_data("y_scale", sc, "FLOAT", "weight"),
                ndarray_to_tensor_data("y_zero_point", zp, "INT8", "bias"),
            ], {}, 19
        if op == "DequantizeLinear":
            x = np.array([[-60, -25, 0], [20, 50, 125]], dtype=np.int8)
            sc = np.array(0.02, dtype=np.float32)
            zp = np.array(0, dtype=np.int8)
            return [
                ndarray_to_tensor_data("x", x, "INT8", "input"),
                ndarray_to_tensor_data("x_scale", sc, "FLOAT", "weight"),
                ndarray_to_tensor_data("x_zero_point", zp, "INT8", "bias"),
            ], {}, 19
        if op == "DynamicQuantizeLinear":
            x = np.array([[-1.5, -0.2, 0.0], [0.6, 1.8, 3.0]], dtype=np.float32)
            return [ndarray_to_tensor_data("x", x, "FLOAT", "input")], {}, 11
        if op == "QLinearConv":
            x = np.array([[[[10, 20, 30], [40, 50, 60], [70, 80, 90]]]], dtype=np.uint8)
            w = np.array([[[[130, 128], [128, 126]]]], dtype=np.uint8)
            return [
                ndarray_to_tensor_data("x", x, "UINT8", "input"),
                ndarray_to_tensor_data("x_scale", np.array(0.02, dtype=np.float32), "FLOAT", "weight"),
                ndarray_to_tensor_data("x_zero_point", np.array(0, dtype=np.uint8), "UINT8", "bias"),
                ndarray_to_tensor_data("w", w, "UINT8", "weight"),
                ndarray_to_tensor_data("w_scale", np.array(0.05, dtype=np.float32), "FLOAT", "weight"),
                ndarray_to_tensor_data("w_zero_point", np.array(128, dtype=np.uint8), "UINT8", "bias"),
                ndarray_to_tensor_data("y_scale", np.array(0.1, dtype=np.float32), "FLOAT", "weight"),
                ndarray_to_tensor_data("y_zero_point", np.array(128, dtype=np.uint8), "UINT8", "bias"),
            ], {"strides": [1, 1], "pads": [0, 0, 0, 0], "dilations": [1, 1], "group": 1}, 10
        if op == "QLinearMatMul":
            a = np.array([[10, 20], [30, 40]], dtype=np.uint8)
            b = np.array([[130, 128], [129, 126]], dtype=np.uint8)
            return [
                ndarray_to_tensor_data("a", a, "UINT8", "input"),
                ndarray_to_tensor_data("a_scale", np.array(0.05, dtype=np.float32), "FLOAT", "weight"),
                ndarray_to_tensor_data("a_zero_point", np.array(0, dtype=np.uint8), "UINT8", "bias"),
                ndarray_to_tensor_data("b", b, "UINT8", "weight"),
                ndarray_to_tensor_data("b_scale", np.array(0.1, dtype=np.float32), "FLOAT", "weight"),
                ndarray_to_tensor_data("b_zero_point", np.array(128, dtype=np.uint8), "UINT8", "bias"),
                ndarray_to_tensor_data("y_scale", np.array(0.2, dtype=np.float32), "FLOAT", "weight"),
                ndarray_to_tensor_data("y_zero_point", np.array(128, dtype=np.uint8), "UINT8", "bias"),
            ], {}, 10
        if op == "CastLike":
            x = np.array([[-3.7, -0.5, 1.25], [2.9, 10.0, 127.0]], dtype=np.float32)
            tgt = np.array([[0, 0, 0]], dtype=np.int8)
            return [ndarray_to_tensor_data("input", x, "FLOAT", "input"), ndarray_to_tensor_data("target_type", tgt, "INT8", "weight")], {}, 19
        return [], {}, self.default_opset

    def validate(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ValidationResult:
        if self.op_type in ("QuantizeLinear", "DequantizeLinear"):
            sc = tensor_data_to_ndarray(inputs[1])
            if np.any(sc == 0):
                return ValidationResult(valid=False, errors=[FieldError(field=f"inputs.{inputs[1].name}", message_zh="量化比例 scale 不能为 0。")])
        return ValidationResult(valid=True)

    def _run(self, inputs: list[TensorData], attrs: dict[str, Any]):
        op = self.op_type
        if op == "QuantizeLinear":
            x = tensor_data_to_ndarray(inputs[0]).astype(np.float64)
            sc = tensor_data_to_ndarray(inputs[1]).astype(np.float64)
            zp_td = inputs[2] if len(inputs) >= 3 and inputs[2] is not None else None
            qdt = zp_td.dtype if zp_td else "UINT8"
            zp = tensor_data_to_ndarray(zp_td).astype(np.float64) if zp_td else 0.0
            qmin, qmax = _qrange(qdt)
            y = np.clip(np.rint(x / sc) + zp, qmin, qmax).astype(np_dtype_of(qdt))
            return [ndarray_to_tensor_data("y", y, qdt, "output")]

        if op == "DequantizeLinear":
            x = tensor_data_to_ndarray(inputs[0]).astype(np.float64)
            sc = tensor_data_to_ndarray(inputs[1]).astype(np.float64)
            zp = tensor_data_to_ndarray(inputs[2]).astype(np.float64) if len(inputs) >= 3 and inputs[2] is not None else 0.0
            y = ((x - zp) * sc).astype(np_dtype_of(inputs[1].dtype))
            return [ndarray_to_tensor_data("y", y, inputs[1].dtype, "output")]

        if op == "DynamicQuantizeLinear":
            x = tensor_data_to_ndarray(inputs[0]).astype(np.float32)
            mn = float(min(0.0, np.min(x)))
            mx = float(max(0.0, np.max(x)))
            sc = np.float32((mx - mn) / 255.0 if mx > mn else 1.0)
            zp = np.uint8(np.clip(np.rint(-mn / sc), 0, 255))
            y = np.clip(np.rint(x / sc) + float(zp), 0, 255).astype(np.uint8)
            return [
                ndarray_to_tensor_data("y", y, "UINT8", "output"),
                ndarray_to_tensor_data("y_scale", np.array(sc, dtype=np.float32), "FLOAT", "output"),
                ndarray_to_tensor_data("y_zero_point", np.array(zp, dtype=np.uint8), "UINT8", "output"),
            ]

        if op == "QLinearConv":
            x = (tensor_data_to_ndarray(inputs[0]).astype(np.float64) - float(inputs[2].flat[0])) * float(inputs[1].flat[0])
            w = (tensor_data_to_ndarray(inputs[3]).astype(np.float64) - float(inputs[5].flat[0])) * float(inputs[4].flat[0])
            y_sc = float(inputs[6].flat[0])
            y_zp = float(inputs[7].flat[0])
            y_dt = inputs[7].dtype
            qmin, qmax = _qrange(y_dt)
            n, c_in, h_in, w_in = x.shape
            c_out, c_pg, kh, kw = w.shape
            st = [int(v) for v in attrs.get("strides", [1, 1])]
            pads = [int(v) for v in attrs.get("pads", [0, 0, 0, 0])]
            ho_max = (h_in + pads[0] + pads[2] - kh) // st[0] + 1
            wo_max = (w_in + pads[1] + pads[3] - kw) // st[1] + 1
            y_fp = np.zeros((n, c_out, ho_max, wo_max), dtype=np.float64)
            for ni in range(n):
                for oc in range(c_out):
                    for ho in range(ho_max):
                        for wo in range(wo_max):
                            acc = 0.0
                            for ic in range(c_pg):
                                for r in range(kh):
                                    for c in range(kw):
                                        hi, wi = ho * st[0] - pads[0] + r, wo * st[1] - pads[1] + c
                                        if 0 <= hi < h_in and 0 <= wi < w_in:
                                            acc += x[ni, ic, hi, wi] * w[oc, ic, r, c]
                            y_fp[ni, oc, ho, wo] = acc
            yq = np.clip(np.rint(y_fp / y_sc) + y_zp, qmin, qmax).astype(np_dtype_of(y_dt))
            return [ndarray_to_tensor_data("y", yq, y_dt, "output")]

        if op == "QLinearMatMul":
            a_int = tensor_data_to_ndarray(inputs[0]).astype(np.int32) - int(inputs[2].flat[0])
            b_int = tensor_data_to_ndarray(inputs[3]).astype(np.int32) - int(inputs[5].flat[0])
            a_sc = np.float32(inputs[1].flat[0])
            b_sc = np.float32(inputs[4].flat[0])
            y_sc = np.float32(inputs[6].flat[0])
            y_zp = np.float32(inputs[7].flat[0])
            y_dt = inputs[7].dtype
            qmin, qmax = _qrange(y_dt)
            mult = np.float32((a_sc * b_sc) / y_sc)
            acc = np.matmul(a_int, b_int).astype(np.float32)
            yq = np.clip(np.rint(acc * mult) + y_zp, qmin, qmax).astype(np_dtype_of(y_dt))
            return [ndarray_to_tensor_data("y", yq, y_dt, "output")]

        if op == "CastLike":
            x = tensor_data_to_ndarray(inputs[0])
            tgt_dt = inputs[1].dtype
            y = x.astype(np_dtype_of(tgt_dt))
            return [ndarray_to_tensor_data("output", y, tgt_dt, "output")]
        return []

    def infer_shape(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> dict[str, Any]:
        outs = self._run(inputs, attrs)
        return {"output_shapes": [o.shape for o in outs], "derivation_zh": f"{self.op_type}: {[o.shape for o in outs]} ({[o.dtype for o in outs]})。"}

    def compute(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> list[TensorData]:
        return self._run(inputs, attrs)

    def generate_steps(self, inputs: list[TensorData], outputs: list[TensorData], attrs: dict[str, Any], opset: int):
        in_td = inputs[0]
        out_td = outputs[0]
        in_arr = tensor_data_to_ndarray(in_td)
        out_arr = tensor_data_to_ndarray(out_td)
        steps: list[AnimationStep] = []
        trace_entries: dict[str, TraceEntry] = {}

        for lin in range(min(out_td.size, MAX_ANIMATION_STEPS)):
            oc = coords_from_linear(lin, out_td.shape)
            yv = clean_scalar(out_arr[tuple(oc)], out_td.dtype)
            if self.op_type in ("QuantizeLinear", "DequantizeLinear", "DynamicQuantizeLinear", "CastLike"):
                xv = clean_scalar(in_arr[tuple(oc)], in_td.dtype)
                hl = [
                    StepHighlight(tensor_id=in_td.name, coords=oc, linear_index=lin, role="input", group_id=f"g{lin%4}", label=f"#{lin+1}", value=xv),
                    StepHighlight(tensor_id=out_td.name, coords=oc, linear_index=lin, role="output", group_id=f"g{lin%4}", label=f"#{lin+1}", value=yv),
                ]
                if self.op_type == "QuantizeLinear":
                    sc_v = float(inputs[1].flat[0])
                    zp_v = int(inputs[2].flat[0]) if len(inputs) >= 3 else 0
                    desc = f"quantize: round({xv} / {sc_v}) + {zp_v} = {yv} ({out_td.dtype})"
                    latex = rf"\text{{saturate}}(\text{{round}}({xv}/{sc_v})+{zp_v}) = {yv}"
                elif self.op_type == "DequantizeLinear":
                    sc_v = float(inputs[1].flat[0])
                    zp_v = int(inputs[2].flat[0]) if len(inputs) >= 3 else 0
                    desc = f"dequantize: ({xv} - {zp_v}) × {sc_v} = {yv}"
                    latex = rf"({xv} - {zp_v})\cdot {sc_v} = {yv}"
                elif self.op_type == "DynamicQuantizeLinear":
                    sc_v = float(outputs[1].flat[0])
                    zp_v = int(outputs[2].flat[0])
                    desc = f"动态算出 scale={sc_v:.4f}, zp={zp_v} → q={yv}"
                    latex = rf"\text{{saturate}}(\text{{round}}({xv}/{sc_v:.4f})+{zp_v}) = {yv}"
                else:
                    desc = f"CastLike 转换 {in_td.dtype}({xv}) → {out_td.dtype}({yv})"
                    latex = rf"\text{{CastLike}}({xv}) = {yv}"
            else:
                hl = [StepHighlight(tensor_id=out_td.name, coords=oc, linear_index=lin, role="output", group_id="out", label=f"#{lin+1}", value=yv)]
                desc = f"反量化乘加并重新量化到 {out_td.name}{oc} = {yv} ({out_td.dtype})。"
                latex = rf"{out_td.name}{oc} = {yv}"

            writes = [StepWrite(tensor_id=out_td.name, coords=oc, linear_index=lin, value=yv, mode="set", group_id="out", label=f"#{lin+1}")]
            if self.op_type == "DynamicQuantizeLinear" and lin == 0:
                writes.append(StepWrite(tensor_id="y_scale", coords=[], linear_index=0, value=clean_scalar(outputs[1].flat[0], "FLOAT"), mode="set", group_id="g1", label="scale"))
                writes.append(StepWrite(tensor_id="y_zero_point", coords=[], linear_index=0, value=clean_scalar(outputs[2].flat[0], "UINT8"), mode="set", group_id="g2", label="zp"))

            trace_entries[trace_key(out_td.name, oc)] = TraceEntry(key=trace_key(out_td.name, oc), tensor_id=out_td.name, coords=oc, linear_index=lin, value=yv, formula_zh=desc)
            steps.append(AnimationStep(index=lin, title_zh=f"量化/转换 {out_td.name}{oc} = {yv}", description_zh=desc, formula_latex=latex, highlights=hl, writes=writes))

        in_b = DTYPE_BYTE_SIZE.get(in_td.dtype, 4)
        out_b = DTYPE_BYTE_SIZE.get(out_td.dtype, 1)
        return steps, TraceMap(entries=trace_entries), False, "", {
            "total_steps_estimated": out_td.size,
            "byte_summary": {
                "from_dtype": in_td.dtype,
                "to_dtype": out_td.dtype,
                "elem_bytes_before": in_b,
                "elem_bytes_after": out_b,
                "total_bytes_before": in_td.size * in_b,
                "total_bytes_after": out_td.size * out_b,
            },
        }

    def explain(self, inputs: list[TensorData], outputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ExplainPayload:
        return ExplainPayload(
            principle_zh=f"{self.zh_name}（{self.op_type}）：{self.summary_zh}",
            formulas_latex=[r"q = \text{clip}(\text{round}(x/\text{scale}) + z_p, q_{min}, q_{max})"],
            shape_derivation_zh=f"{[i.shape for i in inputs]} → {[o.shape for o in outputs]}",
            dtype_rules_zh=f"{inputs[0].dtype} → {[o.dtype for o in outputs]}",
            param_stats=ParamStats(input_elements=inputs[0].size, output_elements=outputs[0].size),
            code_numpy=f"# Quantization / CastLike: {self.op_type}",
            code_pytorch=f"# torch.quantize_per_tensor / dequantize",
            code_cpp=f"// {self.op_type} integer affine quantization",
            onnx_doc_url=f"https://onnx.ai/onnx/operators/onnx__{self.op_type}.html",
            deployment_notes_zh="RK3588 / RK1820 提示：QDQ 模型中的 QuantizeLinear / DequantizeLinear 用于描述定点缩放因子和零点，而 Cast 仅改数值表示不改缩放比例。",
        )


for _q_spec in [
    ("QuantizeLinear", "线性量化", ["quantizelinear", "quantize", "量化"], "按 y = saturate(round(x / scale) + zero_point) 将浮点映射为 INT8/UINT8。", 19, []),
    ("DequantizeLinear", "线性反量化", ["dequantizelinear", "dequantize", "反量化"], "按 y = (x - zero_point) * scale 将量化整数还原为浮点。", 19, []),
    ("DynamicQuantizeLinear", "动态线性量化", ["dynamicquantizelinear", "动态量化"], "根据输入张量运行期最值动态计算 scale、zero_point 并量化输出 UINT8。", 11, []),
    ("QLinearConv", "量化线性卷积", ["qlinearconv", "qconv"], "在量化域内结合输入/权重/输出的 scale 和 zero_point 直接完成卷积计算。", 10, [AttrSchema(name="strides", type="ints", default=[1, 1], description_zh="步长。"), AttrSchema(name="pads", type="ints", default=[0, 0, 0, 0], description_zh="填充。")]),
    ("QLinearMatMul", "量化矩阵乘法", ["qlinearmatmul", "qmatmul"], "结合 A/B/Y 各自 scale 和 zero_point 执行量化矩阵乘法。", 10, []),
    ("CastLike", "按参考张量转换类型", ["castlike"], "将输入张量转换为与第 2 个参考张量完全相同的 dtype。", 19, []),
]:
    register_operator_instance(QuantCastOperator(*_q_spec))
