"""MatMul operator implementation supporting 2D and broadcasted batched multiplication."""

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


def _broadcast_batch_shapes(sa: list[int], sb: list[int]) -> tuple[list[int] | None, str | None]:
    max_len = max(len(sa), len(sb))
    pa = [1] * (max_len - len(sa)) + list(sa)
    pb = [1] * (max_len - len(sb)) + list(sb)
    out: list[int] = []
    for idx, (da, db) in enumerate(zip(pa, pb)):
        if da == db:
            out.append(da)
        elif da == 1:
            out.append(db)
        elif db == 1:
            out.append(da)
        else:
            return None, f"批量维度第 {idx} 维不兼容：A 为 {da}，B 为 {db}（既不相等也都不为 1，无法广播）。"
    return out, None


@register_operator
class MatMulOperator(BaseOperator):
    def metadata(self) -> OperatorMetadata:
        return OperatorMetadata(
            op_type="MatMul",
            zh_name="矩阵乘法",
            aliases=["matmul", "矩阵乘", "bmm", "批量矩阵乘", "线性投影"],
            categories=["矩阵", "Transformer 相关"],
            summary_zh="执行标准矩阵乘或带前导维广播的批量矩阵乘；高亮左矩阵一行与右矩阵一列的逐项乘积与累加过程。",
            support_status="demo",
            default_opset=13,
            min_opset=1,
            attr_schemas=[],
            presets=[
                PresetInfo(id="2d_2x3_3x2", name_zh="二维矩阵乘 [2,3] × [3,2]", description_zh="经典二维行×列内积演示，输出 [2,2]。"),
                PresetInfo(id="batched_3d", name_zh="批量三维 [2,2,3] × [2,3,2]", description_zh="两个独立 batch 分别执行 2×3 乘以 3×2 矩阵乘法。"),
                PresetInfo(id="broadcast_3d", name_zh="批量广播 [2,2,3] × [1,3,2]", description_zh="右矩阵 batch=1 自动广播匹配左矩阵 batch=2（类似共享权重投影）。"),
            ],
            supports_bias=False,
            view_hints={"primary_view": "matmul_grid", "supports_bidirectional_trace": True},
        )

    def default_inputs(self, preset_id: str | None = None) -> tuple[list[TensorData], dict[str, Any], int]:
        if preset_id == "batched_3d":
            a = np.arange(1, 13, dtype=np.float32).reshape(2, 2, 3)
            b = np.arange(1, 13, dtype=np.float32).reshape(2, 3, 2)
            return ([ndarray_to_tensor_data("A", a, "FLOAT", "input", "批量左矩阵 [2,2,3]"), ndarray_to_tensor_data("B", b, "FLOAT", "input", "批量右矩阵 [2,3,2]")], {}, 13)
        if preset_id == "broadcast_3d":
            a = np.arange(1, 13, dtype=np.float32).reshape(2, 2, 3)
            b = np.array([[[1, 0], [0, 1], [1, -1]]], dtype=np.float32)  # [1, 3, 2]
            return ([ndarray_to_tensor_data("A", a, "FLOAT", "input", "批量左矩阵 [2,2,3]"), ndarray_to_tensor_data("B", b, "FLOAT", "input", "可广播右矩阵 [1,3,2]")], {}, 13)

        a = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
        b = np.array([[7, 8], [9, 10], [11, 12]], dtype=np.float32)
        return ([ndarray_to_tensor_data("A", a, "FLOAT", "input", "左矩阵 A [M=2, K=3]"), ndarray_to_tensor_data("B", b, "FLOAT", "input", "右矩阵 B [K=3, N=2]")], {}, 13)

    def validate(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ValidationResult:
        errors: list[FieldError] = []
        if len(inputs) < 2:
            errors.append(FieldError(field="inputs", message_zh="MatMul 需要两个输入张量 A 和 B。"))
            return ValidationResult(valid=False, errors=errors)

        a, b = inputs[0], inputs[1]
        if len(a.shape) < 1 or len(b.shape) < 1:
            errors.append(FieldError(field="inputs.A.shape", message_zh="MatMul 不支持 0 维标量输入。"))
            return ValidationResult(valid=False, errors=errors)

        if len(a.shape) == 1 and len(b.shape) == 1:
            if a.shape[0] != b.shape[0]:
                errors.append(FieldError(field="inputs.B.shape", message_zh=f"一维向量内积长度不匹配：A 为 {a.shape[0]}，B 为 {b.shape[0]}。"))
            return ValidationResult(valid=len(errors) == 0, errors=errors)

        k_a = a.shape[-1]
        k_b = b.shape[-2] if len(b.shape) >= 2 else b.shape[0]
        if k_a != k_b:
            errors.append(
                FieldError(
                    field="inputs.B.shape",
                    message_zh=f"内维不匹配：A 的最后一维 K={k_a} 必须等于 B 的倒数第二维 K={k_b}。",
                    suggestion_zh=f"请将 B 的对应维改为 {k_a}，或将 A 的最后一维改为 {k_b}。",
                )
            )

        batch_a = a.shape[:-2] if len(a.shape) >= 2 else []
        batch_b = b.shape[:-2] if len(b.shape) >= 2 else []
        _, b_err = _broadcast_batch_shapes(batch_a, batch_b)
        if b_err:
            errors.append(FieldError(field="inputs.B.shape", message_zh=b_err, suggestion_zh="请使批量前导维度相等或将其中一侧设为 1 以支持广播。"))

        return ValidationResult(valid=len(errors) == 0, errors=errors)

    def infer_shape(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> dict[str, Any]:
        sa, sb = inputs[0].shape, inputs[1].shape
        if len(sa) == 1 and len(sb) == 1:
            out_shape: list[int] = []
        elif len(sa) == 1:
            out_shape = sb[:-2] + [sb[-1]]
        elif len(sb) == 1:
            out_shape = sa[:-1]
        else:
            b_shape, _ = _broadcast_batch_shapes(sa[:-2], sb[:-2])
            assert b_shape is not None
            out_shape = b_shape + [sa[-2], sb[-1]]
        return {"output_shapes": [out_shape], "derivation_zh": f"A {sa} × B {sb} → Y {out_shape}。"}

    def compute(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> list[TensorData]:
        a_arr = tensor_data_to_ndarray(inputs[0])
        b_arr = tensor_data_to_ndarray(inputs[1])
        out = np.matmul(a_arr, b_arr)
        return [ndarray_to_tensor_data("Y", out, inputs[0].dtype, "output", "矩阵乘法输出 Y")]

    def generate_steps(
        self,
        inputs: list[TensorData],
        outputs: list[TensorData],
        attrs: dict[str, Any],
        opset: int,
    ) -> tuple[list[AnimationStep], TraceMap, bool, str, dict[str, Any]]:
        a_td, b_td, y_td = inputs[0], inputs[1], outputs[0]
        a_arr = tensor_data_to_ndarray(a_td)
        b_arr = tensor_data_to_ndarray(b_td)
        y_arr = tensor_data_to_ndarray(y_td)

        # Normalize 1D view only if needed; handle >=2D cleanly
        a_2d_plus = a_arr if a_arr.ndim >= 2 else a_arr[np.newaxis, :]
        b_2d_plus = b_arr if b_arr.ndim >= 2 else b_arr[:, np.newaxis]
        m = a_2d_plus.shape[-2]
        k_dim = a_2d_plus.shape[-1]
        n_dim = b_2d_plus.shape[-1]
        batch_shape, _ = _broadcast_batch_shapes(list(a_2d_plus.shape[:-2]), list(b_2d_plus.shape[:-2]))
        assert batch_shape is not None

        batch_total = int(np.prod(batch_shape)) if batch_shape else 1
        total_est = batch_total * m * n_dim

        steps: list[AnimationStep] = []
        trace_entries: dict[str, TraceEntry] = {}
        a_targets: dict[str, list[TraceRef]] = {}
        b_targets: dict[str, list[TraceRef]] = {}
        truncated = False
        trunc_note = ""

        # Iterate over all batch indices
        batch_iter = np.ndindex(*batch_shape) if batch_shape else [()]
        for b_idx in batch_iter:
            # Map broadcasted batch index to A and B batch coordinates
            pa = [1] * (len(batch_shape) - len(a_2d_plus.shape[:-2])) + list(a_2d_plus.shape[:-2])
            pb = [1] * (len(batch_shape) - len(b_2d_plus.shape[:-2])) + list(b_2d_plus.shape[:-2])
            ba_full = [0 if pa[i] == 1 else b_idx[i] for i in range(len(batch_shape))]
            bb_full = [0 if pb[i] == 1 else b_idx[i] for i in range(len(batch_shape))]
            ba = ba_full[len(batch_shape) - len(a_2d_plus.shape[:-2]):]
            bb = bb_full[len(batch_shape) - len(b_2d_plus.shape[:-2]):]

            for i in range(m):
                for j in range(n_dim):
                    if a_arr.ndim == 1 and b_arr.ndim == 1:
                        out_c: list[int] = []
                    elif a_arr.ndim == 1:
                        out_c = list(b_idx) + [j]
                    elif b_arr.ndim == 1:
                        out_c = list(b_idx) + [i]
                    else:
                        out_c = list(b_idx) + [i, j]

                    out_lin = compute_linear_index(out_c, y_td.shape)
                    out_val = clean_scalar(y_arr[tuple(out_c)] if out_c else y_arr.item(), y_td.dtype)
                    out_k = trace_key("Y", out_c)

                    highlights: list[StepHighlight] = []
                    partials: list[PartialCalcItem] = []
                    sources: list[TraceRef] = []
                    running = 0.0

                    for k in range(k_dim):
                        a_c = ([k] if a_arr.ndim == 1 else ba + [i, k])
                        b_c = ([k] if b_arr.ndim == 1 else bb + [k, j])
                        a_val = clean_scalar(a_arr[tuple(a_c)], a_td.dtype)
                        b_val = clean_scalar(b_arr[tuple(b_c)], b_td.dtype)
                        prod = float(a_val) * float(b_val)
                        running += prod
                        gid = f"g{k % 4}"
                        a_lin = compute_linear_index(a_c, a_td.shape)
                        b_lin = compute_linear_index(b_c, b_td.shape)

                        highlights.append(StepHighlight(tensor_id="A", coords=a_c, linear_index=a_lin, role="input", group_id=gid, label=f"k{k}", value=a_val))
                        highlights.append(StepHighlight(tensor_id="B", coords=b_c, linear_index=b_lin, role="input", group_id=gid, label=f"k{k}", value=b_val))
                        sources.append(TraceRef(tensor_id="A", coords=a_c, linear_index=a_lin, value=a_val, role="input", note_zh=f"× B{b_c}={b_val}"))
                        sources.append(TraceRef(tensor_id="B", coords=b_c, linear_index=b_lin, value=b_val, role="input", note_zh=f"× A{a_c}={a_val}"))

                        a_targets.setdefault(trace_key("A", a_c), []).append(TraceRef(tensor_id="Y", coords=out_c, linear_index=out_lin, value=out_val, role="output"))
                        b_targets.setdefault(trace_key("B", b_c), []).append(TraceRef(tensor_id="Y", coords=out_c, linear_index=out_lin, value=out_val, role="output"))

                        partials.append(
                            PartialCalcItem(
                                label=f"k={k}: A{a_c} × B{b_c}",
                                input_coords=a_c,
                                input_val=a_val,
                                weight_coords=b_c,
                                weight_val=b_val,
                                product=clean_scalar(prod, y_td.dtype),
                                running_sum=clean_scalar(running, y_td.dtype),
                            )
                        )

                    trace_entries[out_k] = TraceEntry(
                        key=out_k, tensor_id="Y", coords=out_c, linear_index=out_lin, value=out_val,
                        sources=sources,
                        formula_zh=f"Y{out_c} = A 第 {i} 行 · B 第 {j} 列 = {out_val}",
                    )

                    if len(steps) < MAX_ANIMATION_STEPS:
                        highlights.append(StepHighlight(tensor_id="Y", coords=out_c, linear_index=out_lin, role="output", group_id="out", label="输出", value=out_val))
                        terms_latex = " + ".join(f"{p.input_val}\\cdot {p.weight_val}" for p in partials[:6])
                        if len(partials) > 6:
                            terms_latex += " + \\cdots"
                        batch_prefix = f"batch={list(b_idx)}, " if batch_shape else ""
                        steps.append(
                            AnimationStep(
                                index=len(steps),
                                title_zh=f"计算 Y{out_c} = {out_val}（{batch_prefix}行 {i} × 列 {j}）",
                                description_zh=f"取左矩阵 A 的第 {i} 行与右矩阵 B 的第 {j} 列对应 {k_dim} 项逐对相乘再累加，写入 Y{out_c} = {out_val}。",
                                formula_latex=rf"Y{out_c} = \sum_{{k=0}}^{{{k_dim-1}}} A_{{{i},k}} B_{{k,{j}}} = {terms_latex} = {out_val}",
                                highlights=highlights,
                                writes=[StepWrite(tensor_id="Y", coords=out_c, linear_index=out_lin, value=out_val, mode="set", group_id="out", label="输出")],
                                partial_calcs=partials,
                            )
                        )
                    else:
                        truncated = True

        for ak, refs in a_targets.items():
            c = [int(x) for x in ak.split(":")[1].split(",")]
            v = clean_scalar(a_arr[tuple(c)], a_td.dtype)
            trace_entries[ak] = TraceEntry(key=ak, tensor_id="A", coords=c, linear_index=compute_linear_index(c, a_td.shape), value=v, targets=refs, formula_zh=f"A{c}={v} 参与了 {len(refs)} 个输出格计算。")
        for bk, refs in b_targets.items():
            c = [int(x) for x in bk.split(":")[1].split(",")]
            v = clean_scalar(b_arr[tuple(c)], b_td.dtype)
            trace_entries[bk] = TraceEntry(key=bk, tensor_id="B", coords=c, linear_index=compute_linear_index(c, b_td.shape), value=v, targets=refs, formula_zh=f"B{c}={v} 参与了 {len(refs)} 个输出格计算。")

        if truncated:
            trunc_note = f"总输出元素 {total_est} 超过上限 {MAX_ANIMATION_STEPS}，已截取前 {MAX_ANIMATION_STEPS} 步。"

        return steps, TraceMap(entries=trace_entries), truncated, trunc_note, {"total_steps_estimated": total_est}

    def explain(self, inputs: list[TensorData], outputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ExplainPayload:
        a_td, b_td, y_td = inputs[0], inputs[1], outputs[0]
        k = a_td.shape[-1] if a_td.shape else 1
        macs = y_td.size * k
        return ExplainPayload(
            principle_zh=(
                "MatMul（矩阵乘法）将左矩阵 A 的行向量与右矩阵 B 的列向量做内积：Y[..., i, j] = Σ_k A[..., i, k] × B[..., k, j]。\n"
                "当维度大于 2 时，最后两维执行矩阵乘法，前导维度遵循 NumPy 广播规则（相等或其中一方为 1）。"
            ),
            formulas_latex=[r"Y[\dots, i, j] = \sum_{k=0}^{K-1} A[\dots, i, k] \cdot B[\dots, k, j]"],
            shape_derivation_zh=f"A {a_td.shape} × B {b_td.shape} → Y {y_td.shape}",
            dtype_rules_zh=f"支持浮点及部分整数类型，当前为 {a_td.dtype}。",
            param_stats=ParamStats(input_elements=a_td.size + b_td.size, output_elements=y_td.size, trainable_params=0, estimated_macs=macs, notes_zh=f"乘加计算量 MACs = {macs}。"),
            code_numpy="import numpy as np\ny = np.matmul(a, b)",
            code_pytorch="import torch\ny = torch.matmul(a, b)",
            code_cpp="for (int i=0;i<M;++i) for (int j=0;j<N;++j) { float s=0; for(int k=0;k<K;++k) s+=A[i][k]*B[k][j]; Y[i][j]=s; }",
            onnx_doc_url="https://onnx.ai/onnx/operators/onnx__MatMul.html",
            deployment_notes_zh=(
                "端侧部署提示（RK3588 / RK1820）：\n"
                "1. 在 Transformer / Attention 中，MatMul 决定 QK^T 和 Attn×V 耗时；矩阵 K 维和 N 维尽量对齐到 16/32 的倍数能显著提升矩阵乘单元利用率。\n"
                "2. 注意大批量广播 MatMul 在部分 NPU 工具链中可能被拆分为循环或转换为 1×1 Conv。"
            ),
        )

    def adapt_from_node(self, node_detail: NodeDetailDTO) -> TeachingAdaptationDTO:
        sa = node_detail.inputs[0].shape if len(node_detail.inputs) >= 1 else []
        sb = node_detail.inputs[1].shape if len(node_detail.inputs) >= 2 else []
        if all(isinstance(d, int) and d > 0 for d in sa) and all(isinstance(d, int) and d > 0 for d in sb) and int(np.prod(sa)) <= 24 and int(np.prod(sb)) <= 24:
            a_arr = np.arange(1, int(np.prod(sa)) + 1, dtype=np.float32).reshape(sa)
            b_arr = np.arange(1, int(np.prod(sb)) + 1, dtype=np.float32).reshape(sb)
            sim = self.simulate(inputs=[ndarray_to_tensor_data("A", a_arr, "FLOAT", "input"), ndarray_to_tensor_data("B", b_arr, "FLOAT", "input")], opset=node_detail.opset)
            if sim.valid:
                return TeachingAdaptationDTO(can_teach=True, can_preserve_semantics=True, reason_zh="已按真实矩阵维度生成教学演示。", downscaled=False, substitutions=[], simulation=sim)

        is_batched = len(sa) >= 3 or len(sb) >= 3
        preset = "broadcast_3d" if (is_batched and (len(sa) != len(sb) or (len(sa) >= 3 and len(sb) >= 3 and sa[0] != sb[0]))) else ("batched_3d" if is_batched else "2d_2x3_3x2")
        sim = self.simulate(preset_id=preset, opset=node_detail.opset)
        subs = [TeachingSubstitution(item="矩阵维度", original=f"{sa} × {sb}", adapted=f"{sim.inputs[0].shape} × {sim.inputs[1].shape}", reason_zh="保留二维/批量广播矩阵乘法语义，将 M/K/N 缩至可清晰观察内积累加的小维度。")]
        return TeachingAdaptationDTO(can_teach=True, can_preserve_semantics=True, reason_zh="已适配 MatMul 缩小教学实例。", downscaled=True, substitutions=subs, simulation=sim)
