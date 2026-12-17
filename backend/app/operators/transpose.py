"""Transpose operator implementation with Reshape side-by-side comparison."""

from __future__ import annotations

from typing import Any
import numpy as np

from ..core.registry import register_operator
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
    NodeDetailDTO,
    OperatorMetadata,
    ParamStats,
    PresetInfo,
    StepHighlight,
    StepTransfer,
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
class TransposeOperator(BaseOperator):
    def metadata(self) -> OperatorMetadata:
        return OperatorMetadata(
            op_type="Transpose",
            zh_name="维度转置",
            aliases=["transpose", "permute", "转置", "轴置换", "NCHW转NHWC"],
            categories=["形状与重排"],
            summary_zh="按 perm 排列重新调整张量各轴顺序；与仅改分组不改顺序的 Reshape 有本质区别。",
            support_status="demo",
            default_opset=13,
            min_opset=1,
            attr_schemas=[
                AttrSchema(
                    name="perm",
                    type="ints",
                    default=[1, 0],
                    required=False,
                    description_zh="各输出维对应的输入轴下标排列（必须为 0 到 rank-1 的无重复全排列）。若留空则默认反转所有轴。",
                ),
            ],
            presets=[
                PresetInfo(
                    id="2x3_transpose",
                    name_zh="经典二维转置 [2,3], perm=[1,0]",
                    description_zh="将 2×3 矩阵转置为 3×2，并与同输出形状 [3,2] 的 Reshape 并排对比差异格子。",
                ),
                PresetInfo(
                    id="nchw_to_nhwc",
                    name_zh="四维布局转换 NCHW→NHWC [1,2,2,3], perm=[0,2,3,1]",
                    description_zh="展示端侧部署高频出现的通道后置布局转换。",
                ),
            ],
            supports_bias=False,
            view_hints={"primary_view": "transpose_compare", "supports_bidirectional_trace": True},
        )

    def default_inputs(self, preset_id: str | None = None) -> tuple[list[TensorData], dict[str, Any], int]:
        if preset_id == "nchw_to_nhwc":
            arr = np.arange(1, 13, dtype=np.float32).reshape(1, 2, 2, 3)
            return (
                [ndarray_to_tensor_data("data", arr, "FLOAT", "input", "NCHW 格式输入张量")],
                {"perm": [0, 2, 3, 1]},
                13,
            )
        arr = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
        return (
            [ndarray_to_tensor_data("data", arr, "FLOAT", "input", "输入矩阵 X [2, 3]")],
            {"perm": [1, 0]},
            13,
        )

    def _effective_perm(self, rank: int, attrs: dict[str, Any]) -> list[int]:
        raw = attrs.get("perm")
        if raw is None or (isinstance(raw, list) and len(raw) == 0):
            return list(reversed(range(rank)))
        return [int(x) for x in raw]

    def validate(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ValidationResult:
        errors: list[FieldError] = []
        if not inputs:
            errors.append(FieldError(field="inputs.data", message_zh="缺少输入张量 data。"))
            return ValidationResult(valid=False, errors=errors)
        x = inputs[0]
        rank = len(x.shape)
        if rank == 0:
            errors.append(FieldError(field="inputs.data.shape", message_zh="标量（0维张量）无法进行轴置换。"))
            return ValidationResult(valid=False, errors=errors)

        perm_raw = attrs.get("perm")
        if perm_raw is not None:
            if not isinstance(perm_raw, list):
                errors.append(FieldError(field="attrs.perm", message_zh="perm 必须为整数列表。"))
                return ValidationResult(valid=False, errors=errors)
            if len(perm_raw) > 0:
                if len(perm_raw) != rank:
                    errors.append(
                        FieldError(
                            field="attrs.perm",
                            message_zh=f"perm 长度 {len(perm_raw)} 与输入张量维度数 {rank} 不一致。",
                            suggestion_zh=f"请输入长度为 {rank} 的轴排列，例如 {list(reversed(range(rank)))}。",
                        )
                    )
                else:
                    try:
                        perm = [int(p) for p in perm_raw]
                    except Exception:
                        errors.append(FieldError(field="attrs.perm", message_zh="perm 必须全部为整数。"))
                        return ValidationResult(valid=False, errors=errors)
                    if any(p < 0 or p >= rank for p in perm):
                        errors.append(
                            FieldError(
                                field="attrs.perm",
                                message_zh=f"perm 中存在越界轴索引：{perm}，合法范围为 0 ~ {rank - 1}。",
                                suggestion_zh=f"请使用 0 到 {rank - 1} 的全排列。",
                            )
                        )
                    elif len(set(perm)) != rank:
                        dups = [p for p in set(perm) if perm.count(p) > 1]
                        errors.append(
                            FieldError(
                                field="attrs.perm",
                                message_zh=f"perm 存在重复轴索引 {dups}，轴置换不能重复或遗漏任何维度。",
                                suggestion_zh=f"例如 {list(reversed(range(rank)))}。",
                            )
                        )
        return ValidationResult(valid=len(errors) == 0, errors=errors)

    def infer_shape(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> dict[str, Any]:
        in_shape = inputs[0].shape
        perm = self._effective_perm(len(in_shape), attrs)
        out_shape = [in_shape[p] for p in perm]
        return {
            "output_shapes": [out_shape],
            "derivation_zh": f"输入 {in_shape} 按 perm={perm} 重排：out[k] = in[perm[k]] → {out_shape}。",
        }

    def compute(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> list[TensorData]:
        x_td = inputs[0]
        arr = tensor_data_to_ndarray(x_td)
        perm = self._effective_perm(arr.ndim, attrs)
        out = np.transpose(arr, axes=perm)
        return [ndarray_to_tensor_data("transposed", out, x_td.dtype, "output", "转置后的输出张量")]

    def generate_steps(
        self,
        inputs: list[TensorData],
        outputs: list[TensorData],
        attrs: dict[str, Any],
        opset: int,
    ) -> tuple[list[AnimationStep], TraceMap, bool, str, dict[str, Any]]:
        in_td, out_td = inputs[0], outputs[0]
        in_arr = tensor_data_to_ndarray(in_td)
        out_arr = tensor_data_to_ndarray(out_td)
        perm = self._effective_perm(in_arr.ndim, attrs)
        total = in_td.size

        # Same-output-shape Reshape comparison tensor
        reshape_cmp_arr = np.reshape(in_arr, out_td.shape)
        reshape_cmp_td = ndarray_to_tensor_data(
            "reshape_cmp", reshape_cmp_arr, in_td.dtype, "intermediate", f"同输出形状 Reshape {out_td.shape} 对照"
        )
        diff_coords: list[list[int]] = []

        trace_entries: dict[str, TraceEntry] = {}
        for out_lin in range(total):
            out_c = coords_from_linear(out_lin, out_td.shape)
            # out_c[k] corresponds to in_c[perm[k]]
            in_c = [0] * in_arr.ndim
            for k, p in enumerate(perm):
                in_c[p] = out_c[k]
            in_lin = compute_linear_index(in_c, in_td.shape)
            val = clean_scalar(out_arr[tuple(out_c)], out_td.dtype)
            cmp_val = clean_scalar(reshape_cmp_arr[tuple(out_c)], out_td.dtype)
            if val != cmp_val:
                diff_coords.append(out_c)

            in_k = trace_key("data", in_c)
            out_k = trace_key("transposed", out_c)
            rule = f"perm={perm}: Y{out_c} ← X{in_c}"
            trace_entries[out_k] = TraceEntry(
                key=out_k,
                tensor_id="transposed",
                coords=out_c,
                linear_index=out_lin,
                value=val,
                sources=[TraceRef(tensor_id="data", coords=in_c, linear_index=in_lin, value=val, role="input", note_zh=rule)],
                formula_zh=f"Y{out_c} (线性 {out_lin}) ← X{in_c} (线性 {in_lin}) = {val}",
            )
            trace_entries[in_k] = TraceEntry(
                key=in_k,
                tensor_id="data",
                coords=in_c,
                linear_index=in_lin,
                value=val,
                targets=[TraceRef(tensor_id="transposed", coords=out_c, linear_index=out_lin, value=val, role="output", note_zh=rule)],
                formula_zh=f"X{in_c} (线性 {in_lin}) → Y{out_c} (线性 {out_lin}) = {val}",
            )

        steps: list[AnimationStep] = []
        truncated = False
        trunc_note = ""
        for out_lin in range(total):
            if len(steps) >= MAX_ANIMATION_STEPS:
                truncated = True
                trunc_note = f"总元素数 {total} 超过上限 {MAX_ANIMATION_STEPS}，已截取前 {MAX_ANIMATION_STEPS} 步。"
                break
            out_c = coords_from_linear(out_lin, out_td.shape)
            in_c = [0] * in_arr.ndim
            for k, p in enumerate(perm):
                in_c[p] = out_c[k]
            in_lin = compute_linear_index(in_c, in_td.shape)
            val = clean_scalar(out_arr[tuple(out_c)], out_td.dtype)
            gid = f"g{out_lin % 4}"
            badge = f"#{out_lin + 1}"
            steps.append(
                AnimationStep(
                    index=out_lin,
                    title_zh=f"移动 X{in_c} → Y{out_c} (值={val})",
                    description_zh=f"按 perm={perm}：输入坐标 {in_c}（线性索引 {in_lin}）移动到输出坐标 {out_c}（线性索引 {out_lin}）。",
                    formula_latex=rf"Y{out_c} = X{in_c} = {val}",
                    highlights=[
                        StepHighlight(tensor_id="data", coords=in_c, linear_index=in_lin, role="input", group_id=gid, label=badge, value=val),
                        StepHighlight(tensor_id="transposed", coords=out_c, linear_index=out_lin, role="output", group_id=gid, label=badge, value=val),
                    ],
                    writes=[
                        StepWrite(tensor_id="transposed", coords=out_c, linear_index=out_lin, value=val, mode="set", group_id=gid, label=badge)
                    ],
                    transfers=[
                        StepTransfer(from_tensor="data", from_coords=in_c, to_tensor="transposed", to_coords=out_c, group_id=gid, label=badge, value=val)
                    ],
                )
            )

        extra = {
            "total_steps_estimated": total,
            "reshape_comparison": reshape_cmp_td.model_dump(),
            "reshape_diff_coords": diff_coords,
        }
        return steps, TraceMap(entries=trace_entries), truncated, trunc_note, extra

    def explain(self, inputs: list[TensorData], outputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ExplainPayload:
        in_td, out_td = inputs[0], outputs[0]
        perm = self._effective_perm(len(in_td.shape), attrs)
        return ExplainPayload(
            principle_zh=(
                "Transpose（维度转置）按照 perm 重新置换张量轴的次序：输出第 k 维来自输入第 perm[k] 维。"
                "因为改变了维度相对顺序，数据在行主序内存中的真实排列发生了打乱（例如列与行互换、NCHW 转 NHWC），"
                "这与保持线性内存顺序完全不变、只重新切分维度的 Reshape 有根本差异。"
            ),
            formulas_latex=[
                r"Y[i_0, i_1, \dots, i_{r-1}] = X[j_0, j_1, \dots, j_{r-1}],\quad \text{其中 } j_{\text{perm}[k]} = i_k"
            ],
            shape_derivation_zh=f"data {in_td.shape} --(perm={perm})--> transposed {out_td.shape}",
            dtype_rules_zh=f"保持 dtype ({in_td.dtype}) 不变。",
            param_stats=ParamStats(input_elements=in_td.size, output_elements=out_td.size, trainable_params=0, estimated_macs=0),
            code_numpy=f"import numpy as np\ny = np.transpose(x, axes={perm})",
            code_pytorch=f"import torch\ny = x.permute({perm}).contiguous()",
            code_cpp=f"// 多维步幅搬运: out[i0..ir] = in[j0..jr] where j[perm[k]] = i[k]",
            onnx_doc_url="https://onnx.ai/onnx/operators/onnx__Transpose.html",
            deployment_notes_zh=(
                "端侧部署提示（RK3588 / RK1820）：\n"
                "1. 连续的 NCHW↔NHWC Transpose 往往会在模型优化阶段被合并/消除，或转成硬件布局重排。\n"
                "2. 注意 Softmax/Attention 前后非相邻轴的 Transpose 会打断内存连续性，在 NPU 上容易触发额外 DMA 搬运或 CPU 回退。"
            ),
        )

    def adapt_from_node(self, node_detail: NodeDetailDTO) -> TeachingAdaptationDTO:
        orig_in = node_detail.inputs[0].shape if node_detail.inputs else []
        perm_attr = None
        for a in node_detail.attributes:
            if a.name == "perm" and isinstance(a.value, list):
                perm_attr = [int(x) for x in a.value]

        if all(isinstance(d, int) and d > 0 for d in orig_in) and len(orig_in) > 0 and int(np.prod(orig_in)) <= 24:
            arr = np.arange(1, int(np.prod(orig_in)) + 1, dtype=np.float32).reshape(orig_in)
            perm = perm_attr or list(reversed(range(len(orig_in))))
            sim = self.simulate(inputs=[ndarray_to_tensor_data("data", arr, "FLOAT", "input")], attrs={"perm": perm}, opset=node_detail.opset)
            return TeachingAdaptationDTO(can_teach=True, can_preserve_semantics=True, reason_zh="已按原节点形状和 perm 生成教学动画。", downscaled=False, substitutions=[], simulation=sim)

        rank = len(orig_in) if orig_in else (len(perm_attr) if perm_attr else 2)
        if rank == 4:
            teach_shape = [1, 2, 2, 3]
            perm = perm_attr if (perm_attr and len(perm_attr) == 4) else [0, 2, 3, 1]
        elif rank == 3:
            teach_shape = [2, 2, 3]
            perm = perm_attr if (perm_attr and len(perm_attr) == 3) else [0, 2, 1]
        else:
            teach_shape = [2, 3]
            perm = perm_attr if (perm_attr and len(perm_attr) == 2) else [1, 0]
        arr = np.arange(1, int(np.prod(teach_shape)) + 1, dtype=np.float32).reshape(teach_shape)
        sim = self.simulate(inputs=[ndarray_to_tensor_data("data", arr, "FLOAT", "input")], attrs={"perm": perm}, opset=node_detail.opset)
        subs = [TeachingSubstitution(item="输入形状", original=str(orig_in), adapted=str(teach_shape), reason_zh=f"保留原始 perm={perm} 轴置换语义，将各轴尺寸缩至教学可观测大小。")]
        return TeachingAdaptationDTO(can_teach=True, can_preserve_semantics=True, reason_zh=f"已适配 Transpose (perm={perm})。", downscaled=True, substitutions=subs, simulation=sim)
