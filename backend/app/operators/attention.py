"""Dedicated multi-stage Scaled Dot-Product Multi-Head Attention operator (ONNX Opset 23)."""

from __future__ import annotations

import math
from typing import Any
import numpy as np

from ..core.registry import register_operator
from ..core.tensor_utils import (
    clean_scalar,
    compute_linear_index,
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


@register_operator
class AttentionOperator(BaseOperator):
    def metadata(self) -> OperatorMetadata:
        return OperatorMetadata(
            op_type="Attention",
            zh_name="缩放点积多头注意力",
            aliases=["attention", "mha", "自注意力", "注意力", "sdpa"],
            categories=["Transformer 相关", "矩阵"],
            summary_zh="ONNX 标准 Attention：分三阶段演示 QK^T/√d_k（含因果掩码）→ 行级 Softmax 注意力权重 → 加权求和 P·V。",
            support_status="demo",
            default_opset=23,
            min_opset=23,
            attr_schemas=[
                AttrSchema(name="is_causal", type="int", default=0, options=[0, 1], description_zh="1=启用下三角因果掩码（屏蔽未来 Token）。"),
                AttrSchema(name="scale", type="float", default=0.0, description_zh="缩放系数（0 表示自动采用 1/√d_k）。"),
            ],
            presets=[
                PresetInfo(id="sdpa_4d", name_zh="3 Token 缩放点积注意力 [1,1,3,2]", description_zh="完整展示 Q×K^T/√d → Softmax 权重矩阵 → 乘 V 输出。"),
                PresetInfo(id="causal_4d", name_zh="因果掩码自注意力 (is_causal=1)", description_zh="上三角掩码置为 -inf，Softmax 后上三角权重严格为 0。"),
            ],
            supports_bias=False,
            view_hints={"primary_view": "attention_stages", "supports_bidirectional_trace": True},
        )

    def default_inputs(self, preset_id: str | None = None) -> tuple[list[TensorData], dict[str, Any], int]:
        q = np.array([[[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]]], dtype=np.float32)  # [1, 1, 3, 2]
        k = np.array([[[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]]], dtype=np.float32)
        v = np.array([[[[10.0, 0.0], [0.0, 20.0], [5.0, 5.0]]]], dtype=np.float32)
        is_c = 1 if preset_id == "causal_4d" else 0
        return (
            [
                ndarray_to_tensor_data("Q", q, "FLOAT", "input", "Query [B, H, S_q, D_k]"),
                ndarray_to_tensor_data("K", k, "FLOAT", "input", "Key [B, H_kv, S_kv, D_k]"),
                ndarray_to_tensor_data("V", v, "FLOAT", "input", "Value [B, H_kv, S_kv, D_v]"),
            ],
            {"is_causal": is_c, "scale": 0.0},
            23,
        )

    def validate(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ValidationResult:
        if len(inputs) < 3:
            return ValidationResult(valid=False, errors=[FieldError(field="inputs", message_zh="Attention 至少需要 Q, K, V 三个输入。")])
        q, k, v = inputs[0], inputs[1], inputs[2]
        if len(q.shape) != 4 or len(k.shape) != 4 or len(v.shape) != 4:
            return ValidationResult(valid=False, errors=[FieldError(field="inputs.Q.shape", message_zh="教学演示支持 4D [B, H, S, D] 输入。")])
        if q.shape[-1] != k.shape[-1]:
            return ValidationResult(valid=False, errors=[FieldError(field="inputs.K.shape", message_zh=f"Q 与 K 的特征维 d_k 不匹配：{q.shape[-1]} != {k.shape[-1]}。")])
        if k.shape[-2] != v.shape[-2]:
            return ValidationResult(valid=False, errors=[FieldError(field="inputs.V.shape", message_zh=f"K 与 V 的序列长度不匹配：{k.shape[-2]} != {v.shape[-2]}。")])
        return ValidationResult(valid=True)

    def _compute_stages(self, inputs: list[TensorData], attrs: dict[str, Any]):
        q = tensor_data_to_ndarray(inputs[0]).astype(np.float64)
        k = tensor_data_to_ndarray(inputs[1]).astype(np.float64)
        v = tensor_data_to_ndarray(inputs[2]).astype(np.float64)
        d_k = q.shape[-1]
        raw_scale = float(attrs.get("scale", 0.0))
        scale = raw_scale if raw_scale > 0 else (1.0 / math.sqrt(d_k))
        is_causal = bool(int(attrs.get("is_causal", 0)))

        # Scores = (Q @ K^T) * scale
        scores = np.matmul(q, np.swapaxes(k, -1, -2)) * scale
        sq, skv = scores.shape[-2], scores.shape[-1]
        masked_scores = scores.copy()
        if is_causal:
            mask = np.triu(np.ones((sq, skv), dtype=bool), k=1)
            masked_scores[..., mask] = -1e9

        m = np.max(masked_scores, axis=-1, keepdims=True)
        exp_s = np.exp(masked_scores - m)
        probs = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
        out = np.matmul(probs, v)
        return scores, probs, out, scale, is_causal

    def infer_shape(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> dict[str, Any]:
        q, _, v = inputs[0], inputs[1], inputs[2]
        out_s = [q.shape[0], q.shape[1], q.shape[2], v.shape[3]]
        return {"output_shapes": [out_s], "derivation_zh": f"Q {q.shape}, K {inputs[1].shape}, V {v.shape} → Y {out_s}。"}

    def compute(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> list[TensorData]:
        _, _, out, _, _ = self._compute_stages(inputs, attrs)
        return [ndarray_to_tensor_data("Y", out, inputs[0].dtype, "output")]

    def generate_steps(self, inputs: list[TensorData], outputs: list[TensorData], attrs: dict[str, Any], opset: int):
        q_td, k_td, v_td, y_td = inputs[0], inputs[1], inputs[2], outputs[0]
        q_arr = tensor_data_to_ndarray(q_td)
        k_arr = tensor_data_to_ndarray(k_td)
        v_arr = tensor_data_to_ndarray(v_td)
        scores, probs, out, scale, is_causal = self._compute_stages(inputs, attrs)

        scores_td = ndarray_to_tensor_data("Scores", scores, q_td.dtype, "intermediate", "阶段一：缩放点积得分 Q·K^T / √d_k")
        probs_td = ndarray_to_tensor_data("Weights", probs, q_td.dtype, "intermediate", "阶段二：行级 Softmax 注意力权重")

        b, h, sq, dk = q_arr.shape
        skv, dv = k_arr.shape[2], v_arr.shape[3]
        steps: list[AnimationStep] = []
        trace_entries: dict[str, TraceEntry] = {}

        # Stage 1: Compute QK^T * scale cell by cell
        for bi in range(b):
            for hi in range(h):
                for i in range(sq):
                    for j in range(skv):
                        sv = clean_scalar(scores[bi, hi, i, j], q_td.dtype)
                        sc = [bi, hi, i, j]
                        slin = compute_linear_index(sc, list(scores.shape))
                        hl = []
                        partials = []
                        acc = 0.0
                        for d in range(dk):
                            qc = [bi, hi, i, d]
                            kc = [bi, hi, j, d]
                            qv = clean_scalar(q_arr[tuple(qc)], q_td.dtype)
                            kv = clean_scalar(k_arr[tuple(kc)], k_td.dtype)
                            acc += float(qv) * float(kv)
                            hl.append(StepHighlight(tensor_id="Q", coords=qc, linear_index=compute_linear_index(qc, q_td.shape), role="input", group_id=f"g{d%4}", label=f"q{d}", value=qv))
                            hl.append(StepHighlight(tensor_id="K", coords=kc, linear_index=compute_linear_index(kc, k_td.shape), role="input", group_id=f"g{d%4}", label=f"k{d}", value=kv))
                            partials.append(PartialCalcItem(label=f"d={d}", input_coords=qc, input_val=qv, weight_coords=kc, weight_val=kv, product=round(float(qv) * float(kv), 4), running_sum=round(acc * scale, 4)))
                        hl.append(StepHighlight(tensor_id="Scores", coords=sc, linear_index=slin, role="intermediate", group_id="out", label="Score", value=sv))
                        steps.append(
                            AnimationStep(
                                index=len(steps),
                                title_zh=f"阶段一（QK^T 得分）：Token {i} 对 Token {j} → {sv}",
                                description_zh=f"计算 Q[{i},:] · K[{j},:] × {scale:.3f} = {sv}" + ("（因果掩码：后续将在 Softmax 屏蔽）" if (is_causal and j > i) else ""),
                                formula_latex=rf"\text{{Score}}[{i},{j}] = \frac{{Q_{i}\cdot K_{j}^T}}{{\sqrt{{{dk}}}}} \approx {sv}",
                                highlights=hl,
                                writes=[StepWrite(tensor_id="Scores", coords=sc, linear_index=slin, value=sv, mode="set", group_id="out", label="S")],
                                partial_calcs=partials,
                            )
                        )

        # Stage 2: Row-wise Softmax on Scores -> Weights
        for bi in range(b):
            for hi in range(h):
                for i in range(sq):
                    hl = []
                    wr = []
                    row_probs = []
                    for j in range(skv):
                        sc = [bi, hi, i, j]
                        slin = compute_linear_index(sc, list(scores.shape))
                        pv = clean_scalar(probs[bi, hi, i, j], q_td.dtype)
                        row_probs.append(float(pv))
                        hl.append(StepHighlight(tensor_id="Scores", coords=sc, linear_index=slin, role="intermediate", group_id=f"g{j%4}", label=f"s{j}", value=clean_scalar(scores[bi, hi, i, j], q_td.dtype)))
                        hl.append(StepHighlight(tensor_id="Weights", coords=sc, linear_index=slin, role="intermediate", group_id=f"g{j%4}", label=f"p{j}", value=pv))
                        wr.append(StepWrite(tensor_id="Weights", coords=sc, linear_index=slin, value=pv, mode="set", group_id=f"g{j%4}", label="P"))
                    steps.append(
                        AnimationStep(
                            index=len(steps),
                            title_zh=f"阶段二（Softmax 权重）：第 {i} 行注意力分布",
                            description_zh=f"对第 {i} 行得分做 Softmax 归一化得到注意力权重 {row_probs}。",
                            formula_latex=rf"P[{i}, :] = \text{{Softmax}}(\text{{Score}}[{i}, :]) = {row_probs}",
                            highlights=hl,
                            writes=wr,
                            extra={"bar_chart": [{"label": f"Token {j}", "value": row_probs[j], "highlight": row_probs[j] == max(row_probs)} for j in range(skv)], "bar_title": f"Query {i} 注意力权重分配"},
                        )
                    )

        # Stage 3: Weighted sum P @ V -> Y
        for bi in range(b):
            for hi in range(h):
                for i in range(sq):
                    for d in range(dv):
                        yc = [bi, hi, i, d]
                        ylin = compute_linear_index(yc, y_td.shape)
                        yv = clean_scalar(out[tuple(yc)], y_td.dtype)
                        hl = []
                        partials = []
                        acc = 0.0
                        for j in range(skv):
                            pc = [bi, hi, i, j]
                            vc = [bi, hi, j, d]
                            pv = clean_scalar(probs[tuple(pc)], q_td.dtype)
                            vv = clean_scalar(v_arr[tuple(vc)], v_td.dtype)
                            acc += float(pv) * float(vv)
                            hl.append(StepHighlight(tensor_id="Weights", coords=pc, linear_index=compute_linear_index(pc, list(probs.shape)), role="intermediate", group_id=f"g{j%4}", label=f"p{j}", value=pv))
                            hl.append(StepHighlight(tensor_id="V", coords=vc, linear_index=compute_linear_index(vc, v_td.shape), role="input", group_id=f"g{j%4}", label=f"v{j}", value=vv))
                            partials.append(PartialCalcItem(label=f"Token {j}: p·v", input_coords=pc, input_val=pv, weight_coords=vc, weight_val=vv, product=round(float(pv) * float(vv), 4), running_sum=round(acc, 4)))
                        hl.append(StepHighlight(tensor_id="Y", coords=yc, linear_index=ylin, role="output", group_id="out", label="输出", value=yv))
                        trace_entries[trace_key("Y", yc)] = TraceEntry(key=trace_key("Y", yc), tensor_id="Y", coords=yc, linear_index=ylin, value=yv, formula_zh=f"Y{yc} = Σ_j P[{i},j]·V[j,{d}] = {yv}")
                        steps.append(
                            AnimationStep(
                                index=len(steps),
                                title_zh=f"阶段三（加权聚合 V）：写入 Y{yc} = {yv}",
                                description_zh=f"用第 {i} 行注意力权重对 Value 第 {d} 维特征加权求和，写入 Y{yc}={yv}。",
                                formula_latex=rf"Y{yc} = \sum_{{j=0}}^{{{skv-1}}} P[{i},j]\cdot V[j,{d}] = {yv}",
                                highlights=hl,
                                writes=[StepWrite(tensor_id="Y", coords=yc, linear_index=ylin, value=yv, mode="set", group_id="out", label="输出")],
                                partial_calcs=partials,
                            )
                        )

        return steps, TraceMap(entries=trace_entries), False, "", {
            "total_steps_estimated": len(steps),
            "intermediate_tensors": [scores_td.model_dump(), probs_td.model_dump()],
        }

    def explain(self, inputs: list[TensorData], outputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ExplainPayload:
        return ExplainPayload(
            principle_zh=(
                "多头缩放点积注意力（Attention）严格分三步计算：\n"
                "1. 相似度计算：Scores = (Q · K^T) / √d_k（若 is_causal=1，则对 j > i 施加 -∞ 因果掩码）；\n"
                "2. 概率归一化：Weights = Softmax(Scores, axis=-1)；\n"
                "3. 上下文聚合：Y = Weights · V。"
            ),
            formulas_latex=[r"\text{Attention}(Q,K,V) = \text{Softmax}\left(\frac{QK^T}{\sqrt{d_k}} + M\right)V"],
            shape_derivation_zh=f"Q {inputs[0].shape}, K {inputs[1].shape}, V {inputs[2].shape} → Y {outputs[0].shape}",
            dtype_rules_zh=f"输出类型 {outputs[0].dtype}。",
            param_stats=ParamStats(input_elements=sum(i.size for i in inputs), output_elements=outputs[0].size),
            code_numpy="# scores = (Q @ K.swapaxes(-1,-2)) / sqrt(dk); P = softmax(scores); Y = P @ V",
            code_pytorch="y = F.scaled_dot_product_attention(q, k, v, is_causal=bool(is_causal))",
            code_cpp="// FlashAttention / tiled QK^T -> Softmax -> PV",
            onnx_doc_url="https://onnx.ai/onnx/operators/onnx__Attention.html",
            deployment_notes_zh="端侧部署提示：注意力矩阵大小随序列长度呈 O(S²) 增长，QK^T 与 Softmax 是 LLM Prefill 阶段主要内存与带宽瓶颈。",
        )
