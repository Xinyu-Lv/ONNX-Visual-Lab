"""Cast operator implementation with byte-width, rounding error, and QuantizeLinear contrast."""

from __future__ import annotations

from typing import Any
import numpy as np

from ..core.registry import register_operator
from ..core.tensor_utils import (
    DTYPE_BYTE_SIZE,
    MAX_ANIMATION_STEPS,
    clean_scalar,
    coords_from_linear,
    ndarray_to_tensor_data,
    normalize_dtype,
    np_dtype_of,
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

SUPPORTED_CAST_DTYPES = ["FLOAT", "FLOAT16", "INT32", "INT16", "INT8", "UINT8", "INT64", "BOOL"]


@register_operator
class CastOperator(BaseOperator):
    def metadata(self) -> OperatorMetadata:
        return OperatorMetadata(
            op_type="Cast",
            zh_name="数据类型转换",
            aliases=["cast", "类型转换", "转int8", "转fp16", "dtype转换"],
            categories=["类型与量化"],
            summary_zh="将张量元素按 C/IEEE 规则直接转换为目标数值类型（不同于带有 scale 和 zero_point 的 QuantizeLinear 线性量化）。",
            support_status="demo",
            default_opset=19,
            min_opset=1,
            attr_schemas=[
                AttrSchema(
                    name="to",
                    type="string",
                    default="INT8",
                    required=True,
                    options=SUPPORTED_CAST_DTYPES,
                    description_zh="目标数据类型（ONNX 内部以 TensorProto.DataType 枚举值存储，如 FLOAT=1, UINT8=2, INT8=3, INT32=6, INT64=7, BOOL=9, FLOAT16=10）。",
                ),
            ],
            presets=[
                PresetInfo(
                    id="float_to_int8",
                    name_zh="FLOAT → INT8 截断与字节变化",
                    description_zh="包含负小数 (-3.7)、纯小数 (-0.5, 1.25, 2.9) 和 127.0，直观展示向零截断与 4B→1B 变化。",
                ),
                PresetInfo(
                    id="float_to_fp16",
                    name_zh="FLOAT → FLOAT16 精度舍入误差",
                    description_zh="展示十进制小数或大数在 FP16 下尾数缩减产生的舍入误差。",
                ),
                PresetInfo(
                    id="float_to_bool",
                    name_zh="FLOAT → BOOL 真值映射",
                    description_zh="非零值转为 True，0.0 转为 False。",
                ),
            ],
            supports_bias=False,
            view_hints={"primary_view": "cast_diff", "supports_bidirectional_trace": True},
        )

    def default_inputs(self, preset_id: str | None = None) -> tuple[list[TensorData], dict[str, Any], int]:
        if preset_id == "float_to_fp16":
            arr = np.array([[0.1, 0.333333, 1.0009766], [3.1415927, 1024.25, 65504.0]], dtype=np.float32)
            return ([ndarray_to_tensor_data("input", arr, "FLOAT", "input", "FLOAT32 输入张量")], {"to": "FLOAT16"}, 19)
        if preset_id == "float_to_bool":
            arr = np.array([[-3.5, 0.0, 0.001], [1.0, -0.0, 42.0]], dtype=np.float32)
            return ([ndarray_to_tensor_data("input", arr, "FLOAT", "input", "数值输入张量")], {"to": "BOOL"}, 19)

        arr = np.array([[-3.7, -0.5, 0.0], [1.25, 2.9, 127.0]], dtype=np.float32)
        return ([ndarray_to_tensor_data("input", arr, "FLOAT", "input", "FLOAT32 输入张量")], {"to": "INT8"}, 19)

    def validate(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ValidationResult:
        errors: list[FieldError] = []
        if not inputs:
            errors.append(FieldError(field="inputs.input", message_zh="缺少输入张量 input。"))
            return ValidationResult(valid=False, errors=errors)

        to_dt = normalize_dtype(str(attrs.get("to", "INT8")))
        if to_dt not in SUPPORTED_CAST_DTYPES:
            errors.append(
                FieldError(
                    field="attrs.to",
                    message_zh=f"不支持或未知的目标类型 to='{attrs.get('to')}'。",
                    suggestion_zh=f"可选值：{', '.join(SUPPORTED_CAST_DTYPES)}。",
                )
            )
        return ValidationResult(valid=len(errors) == 0, errors=errors)

    def infer_shape(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> dict[str, Any]:
        s = inputs[0].shape
        to_dt = normalize_dtype(str(attrs.get("to", "INT8")))
        return {
            "output_shapes": [s],
            "derivation_zh": f"形状保持不变：{inputs[0].dtype} {s} → {to_dt} {s}。",
        }

    def compute(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> list[TensorData]:
        in_td = inputs[0]
        arr = tensor_data_to_ndarray(in_td)
        to_dt = normalize_dtype(str(attrs.get("to", "INT8")))
        np_dt = np_dtype_of(to_dt)
        if to_dt == "BOOL":
            out = arr.astype(np.bool_)
        else:
            out = arr.astype(np_dt)
        return [ndarray_to_tensor_data("output", out, to_dt, "output", f"转换后的 {to_dt} 输出张量")]

    def generate_steps(
        self,
        inputs: list[TensorData],
        outputs: list[TensorData],
        attrs: dict[str, Any],
        opset: int,
    ) -> tuple[list[AnimationStep], TraceMap, bool, str, dict[str, Any]]:
        in_td, out_td = inputs[0], outputs[0]
        to_dt = out_td.dtype
        in_bytes = DTYPE_BYTE_SIZE.get(in_td.dtype, 4)
        out_bytes = DTYPE_BYTE_SIZE.get(to_dt, 4)
        total = in_td.size
        steps: list[AnimationStep] = []
        trace_entries: dict[str, TraceEntry] = {}
        truncated = False
        trunc_note = ""

        for lin in range(total):
            c = coords_from_linear(lin, in_td.shape)
            xv = clean_scalar(in_td.flat[lin], in_td.dtype)
            yv = clean_scalar(out_td.flat[lin], out_td.dtype)

            if to_dt == "BOOL" or in_td.dtype == "BOOL":
                err_val = None
                err_desc = "布尔真值转换"
            else:
                err_val = round(float(yv) - float(xv), 6)
                err_desc = f"舍入/截断误差 = {err_val}"

            in_k = trace_key("input", c)
            out_k = trace_key("output", c)
            trace_entries[out_k] = TraceEntry(
                key=out_k, tensor_id="output", coords=c, linear_index=lin, value=yv,
                sources=[TraceRef(tensor_id="input", coords=c, linear_index=lin, value=xv, role="input", note_zh=f"{in_td.dtype}→{to_dt}, {err_desc}")],
                formula_zh=f"Y{c} = Cast({xv}, {to_dt}) = {yv}",
            )
            trace_entries[in_k] = TraceEntry(
                key=in_k, tensor_id="input", coords=c, linear_index=lin, value=xv,
                targets=[TraceRef(tensor_id="output", coords=c, linear_index=lin, value=yv, role="output", note_zh=f"{in_td.dtype}→{to_dt}")],
                formula_zh=f"X{c}={xv} ({in_td.dtype}) → Y{c}={yv} ({to_dt})",
            )

            if len(steps) < MAX_ANIMATION_STEPS:
                gid = f"g{lin % 4}"
                badge = f"#{lin + 1}"
                steps.append(
                    AnimationStep(
                        index=lin,
                        title_zh=f"类型转换 {c}: {xv} ({in_td.dtype}) → {yv} ({to_dt})",
                        description_zh=f"单元素字节 {in_bytes}B → {out_bytes}B；{err_desc}。",
                        formula_latex=rf"\text{{Cast}}_{{{in_td.dtype}\to {to_dt}}}({xv}) = {yv}",
                        highlights=[
                            StepHighlight(tensor_id="input", coords=c, linear_index=lin, role="input", group_id=gid, label=badge, value=xv),
                            StepHighlight(tensor_id="output", coords=c, linear_index=lin, role="output", group_id=gid, label=badge, value=yv),
                        ],
                        writes=[StepWrite(tensor_id="output", coords=c, linear_index=lin, value=yv, mode="set", group_id=gid, label=badge)],
                        extra={
                            "from_dtype": in_td.dtype,
                            "to_dtype": to_dt,
                            "from_val": xv,
                            "to_val": yv,
                            "bytes_before": in_bytes,
                            "bytes_after": out_bytes,
                            "rounding_error": err_val,
                        },
                    )
                )
            else:
                truncated = True

        if truncated:
            trunc_note = f"元素总数 {total} 超过 {MAX_ANIMATION_STEPS}，已截断步骤。"

        return steps, TraceMap(entries=trace_entries), truncated, trunc_note, {
            "total_steps_estimated": total,
            "byte_summary": {
                "from_dtype": in_td.dtype,
                "to_dtype": to_dt,
                "elem_bytes_before": in_bytes,
                "elem_bytes_after": out_bytes,
                "total_bytes_before": total * in_bytes,
                "total_bytes_after": total * out_bytes,
            },
        }

    def explain(self, inputs: list[TensorData], outputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ExplainPayload:
        in_td, out_td = inputs[0], outputs[0]
        in_b = DTYPE_BYTE_SIZE.get(in_td.dtype, 4)
        out_b = DTYPE_BYTE_SIZE.get(out_td.dtype, 1)
        return ExplainPayload(
            principle_zh=(
                "Cast 执行纯粹的 C/IEEE 数值类型强制转换：例如浮点转整数直接向零截断小数部分（-3.7 → -3），FP32 转 FP16 对尾数进行最近偶舍入。\n"
                "它与线性量化（QuantizeLinear）有本质区别：\n"
                "• Cast：无 scale 与 zero_point，仅改存储精度/截断小数，不重新缩放动态范围（例如 0.3 转 INT8 会直接变成 0！）。\n"
                "• QuantizeLinear：通过 y = saturate(round(x / scale) + zero_point) 把 [-1, 1] 映射到 [-128, 127]，保留相对精度。"
            ),
            formulas_latex=[
                r"\text{Cast: } Y[i] = \text{cast}_{T_{in}\to T_{out}}(X[i])",
                r"\text{对比 QuantizeLinear: } Q[i] = \text{saturate}(\text{round}(X[i]/\text{scale}) + z_p)",
            ],
            shape_derivation_zh=f"形状保持 {in_td.shape} 不变；单元素内存 {in_b} B → {out_b} B，总逻辑内存 {in_td.size * in_b} B → {out_td.size * out_b} B。",
            dtype_rules_zh=f"{in_td.dtype} → {out_td.dtype}。",
            param_stats=ParamStats(input_elements=in_td.size, output_elements=out_td.size, trainable_params=0, estimated_macs=0, notes_zh=f"总逻辑字节：{in_td.size * in_b} B → {out_td.size * out_b} B。"),
            code_numpy=f"import numpy as np\ny = x.astype(np.{np_dtype_of(out_td.dtype).__name__})",
            code_pytorch=f"import torch\ny = x.to(dtype=...)  # 例如 torch.int8 / torch.float16",
            code_cpp=f"for (size_t i = 0; i < N; ++i) y[i] = static_cast<TargetT>(x[i]);",
            onnx_doc_url="https://onnx.ai/onnx/operators/onnx__Cast.html",
            deployment_notes_zh=(
                "端侧部署提示（RK3588 / RK1820）：\n"
                "1. 模型输入/输出节点周围经常出现 Cast(UINT8→FLOAT) 或 Cast(INT64→INT32)。\n"
                "2. 若网络中间误用 Cast(FLOAT→INT8) 替代 QuantizeLinear，小数值特征会全部归零导致精度崩塌。"
            ),
        )

    def adapt_from_node(self, node_detail: NodeDetailDTO) -> TeachingAdaptationDTO:
        from ..core.tensor_utils import ONNX_ELEM_TYPE_TO_STR
        to_dt = "INT8"
        for a in node_detail.attributes:
            if a.name == "to" and a.value is not None:
                if isinstance(a.value, int):
                    to_dt = ONNX_ELEM_TYPE_TO_STR.get(a.value, "FLOAT")
                else:
                    to_dt = normalize_dtype(str(a.value))
        if to_dt not in SUPPORTED_CAST_DTYPES:
            to_dt = "FLOAT"
        in_dt = normalize_dtype(node_detail.inputs[0].dtype if node_detail.inputs else "FLOAT")
        if in_dt == "BOOL":
            arr = np.array([[True, False, True], [False, True, False]], dtype=np.bool_)
        elif in_dt in ("INT64", "INT32", "INT16", "INT8", "UINT8"):
            arr = np.array([[0, 1, 2], [5, 10, 100]], dtype=np_dtype_of(in_dt))
        else:
            in_dt = "FLOAT"
            arr = np.array([[-3.7, -0.5, 0.0], [1.25, 2.9, 127.0]], dtype=np.float32)

        sim = self.simulate(inputs=[ndarray_to_tensor_data("input", arr, in_dt, "input")], attrs={"to": to_dt}, opset=node_detail.opset)
        orig = node_detail.inputs[0].shape if node_detail.inputs else []
        subs = [TeachingSubstitution(item="输入形状", original=str(orig), adapted="[2, 3]", reason_zh=f"保留 {in_dt} → {to_dt} 类型转换规则，使用代表性数值演示截断/舍入效果。")]
        return TeachingAdaptationDTO(can_teach=True, can_preserve_semantics=True, reason_zh=f"已适配 Cast ({in_dt} → {to_dt})。", downscaled=True, substitutions=subs, simulation=sim)
