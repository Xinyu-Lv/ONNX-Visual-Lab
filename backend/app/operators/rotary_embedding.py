"""Dedicated Rotary Position Embedding (RoPE) operator (ONNX Opset 23)."""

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
    AttrSchema,
    ExplainPayload,
    FieldError,
    OperatorMetadata,
    ParamStats,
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
class RotaryEmbeddingOperator(BaseOperator):
    def metadata(self) -> OperatorMetadata:
        return OperatorMetadata(
            op_type="RotaryEmbedding",
            zh_name="旋转位置编码 (RoPE)",
            aliases=["rope", "rotaryembedding", "旋转编码"],
            categories=["Transformer 相关"],
            summary_zh="将特征成对视为二维复数向量，按位置对应的 cos/sin 角度执行二维平面旋转，支持 interleaved=0（前后半拼）与 1（奇偶交错）。",
            support_status="demo",
            default_opset=23,
            min_opset=23,
            attr_schemas=[
                AttrSchema(name="interleaved", type="int", default=0, options=[0, 1], description_zh="配对方式：0=前半与后半配对 (x_i, x_{i+d/2})；1=相邻奇偶配对 (x_{2i}, x_{2i+1})。"),
                AttrSchema(name="rotary_embedding_dim", type="int", default=0, description_zh="参与旋转的维度（0 表示对全部 head_size 旋转）。"),
            ],
            presets=[PresetInfo(id="rope_4d", name_zh="4D 多头位置旋转 [1,1,2,4]", description_zh="2 个 Token、head_size=4（包含 2 组旋转坐标对）。")],
            supports_bias=False,
            view_hints={"primary_view": "rope_pairs", "supports_bidirectional_trace": True},
        )

    def default_inputs(self, preset_id: str | None = None) -> tuple[list[TensorData], dict[str, Any], int]:
        x = np.array([[[[1.0, 0.0, 0.0, 1.0], [1.0, 1.0, 2.0, -1.0]]]], dtype=np.float32)  # [1, 1, 2, 4]
        # cos/sin cache: [seq=2, head_size/2=2] (with position_ids omitted -> 2D or 3D)
        # Wait: let's check ONNX RotaryEmbedding@23 cache shape when position_ids is provided: [max_pos, head_size/2]
        cos_c = np.array([[1.0, 1.0], [0.0, 0.866]], dtype=np.float32)
        sin_c = np.array([[0.0, 0.0], [1.0, 0.5]], dtype=np.float32)
        pos_ids = np.array([[0, 1]], dtype=np.int64)
        return (
            [
                ndarray_to_tensor_data("X", x, "FLOAT", "input", "输入 [B, H, S, D]"),
                ndarray_to_tensor_data("cos_cache", cos_c, "FLOAT", "weight", "余弦缓存 [max_pos, D/2]"),
                ndarray_to_tensor_data("sin_cache", sin_c, "FLOAT", "weight", "正弦缓存 [max_pos, D/2]"),
                ndarray_to_tensor_data("position_ids", pos_ids, "INT64", "input", "Token 位置索引 [B, S]"),
            ],
            {"interleaved": 0, "rotary_embedding_dim": 0},
            23,
        )

    def validate(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ValidationResult:
        if len(inputs) < 3:
            return ValidationResult(valid=False, errors=[FieldError(field="inputs", message_zh="RotaryEmbedding 需要 X, cos_cache, sin_cache。")])
        d = inputs[0].shape[-1]
        if d % 2 != 0:
            return ValidationResult(valid=False, errors=[FieldError(field="inputs.X.shape", message_zh=f"最后一维 {d} 必须为偶数才能成对旋转。")])
        return ValidationResult(valid=True)

    def infer_shape(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> dict[str, Any]:
        return {"output_shapes": [inputs[0].shape], "derivation_zh": f"旋转位置编码不改变形状：{inputs[0].shape}。"}

    def _compute_pairs(self, inputs: list[TensorData], attrs: dict[str, Any]):
        x = tensor_data_to_ndarray(inputs[0]).astype(np.float64)
        cos_c = tensor_data_to_ndarray(inputs[1]).astype(np.float64)
        sin_c = tensor_data_to_ndarray(inputs[2]).astype(np.float64)
        pos_ids = tensor_data_to_ndarray(inputs[3]).astype(np.int64) if len(inputs) >= 4 and inputs[3] is not None else None
        interleaved = bool(int(attrs.get("interleaved", 0)))

        b, h, s, d = x.shape
        rdim = int(attrs.get("rotary_embedding_dim", 0)) or d
        half = rdim // 2
        y = x.copy()
        pairs = []

        for bi in range(b):
            for hi in range(h):
                for si in range(s):
                    pid = int(pos_ids[bi, si]) if pos_ids is not None else si
                    for pi in range(half):
                        i0, i1 = (2 * pi, 2 * pi + 1) if interleaved else (pi, pi + half)
                        x0, x1 = float(x[bi, hi, si, i0]), float(x[bi, hi, si, i1])
                        c = float(cos_c[pid, pi] if cos_c.ndim == 2 else cos_c[bi, si, pi])
                        sn = float(sin_c[pid, pi] if sin_c.ndim == 2 else sin_c[bi, si, pi])
                        y0 = x0 * c - x1 * sn
                        y1 = x0 * sn + x1 * c
                        y[bi, hi, si, i0] = y0
                        y[bi, hi, si, i1] = y1
                        pairs.append((bi, hi, si, pid, pi, i0, i1, x0, x1, c, sn, y0, y1))
        return y, pairs

    def compute(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> list[TensorData]:
        y, _ = self._compute_pairs(inputs, attrs)
        return [ndarray_to_tensor_data("Y", y, inputs[0].dtype, "output")]

    def generate_steps(self, inputs: list[TensorData], outputs: list[TensorData], attrs: dict[str, Any], opset: int):
        x_td, y_td = inputs[0], outputs[0]
        _, pairs = self._compute_pairs(inputs, attrs)
        steps: list[AnimationStep] = []
        trace_entries: dict[str, TraceEntry] = {}

        for idx, (bi, hi, si, pid, pi, i0, i1, x0, x1, c, sn, y0, y1) in enumerate(pairs):
            c0, c1 = [bi, hi, si, i0], [bi, hi, si, i1]
            y0c, y1c = clean_scalar(y0, y_td.dtype), clean_scalar(y1, y_td.dtype)
            x0c, x1c = clean_scalar(x0, x_td.dtype), clean_scalar(x1, x_td.dtype)
            l0 = compute_linear_index(c0, x_td.shape)
            l1 = compute_linear_index(c1, x_td.shape)

            trace_entries[trace_key("Y", c0)] = TraceEntry(key=trace_key("Y", c0), tensor_id="Y", coords=c0, linear_index=l0, value=y0c, sources=[TraceRef(tensor_id="X", coords=c0, linear_index=l0, value=x0c, role="input"), TraceRef(tensor_id="X", coords=c1, linear_index=l1, value=x1c, role="input")], formula_zh=f"Y{c0} = {x0c}·cos - {x1c}·sin = {y0c}")
            trace_entries[trace_key("Y", c1)] = TraceEntry(key=trace_key("Y", c1), tensor_id="Y", coords=c1, linear_index=l1, value=y1c, sources=[TraceRef(tensor_id="X", coords=c0, linear_index=l0, value=x0c, role="input"), TraceRef(tensor_id="X", coords=c1, linear_index=l1, value=x1c, role="input")], formula_zh=f"Y{c1} = {x0c}·sin + {x1c}·cos = {y1c}")

            if len(steps) < MAX_ANIMATION_STEPS:
                steps.append(
                    AnimationStep(
                        index=idx,
                        title_zh=f"旋转 Token {si} (pos={pid}) 第 {pi} 对坐标 ({i0}, {i1})",
                        description_zh=f"将 ({x0c}, {x1c}) 按 cos={c:.3f}, sin={sn:.3f} 旋转得到 ({y0c}, {y1c})。",
                        formula_latex=rf"\begin{{bmatrix}} {y0c} \\ {y1c} \end{{bmatrix}} = \begin{{bmatrix}} {c:.3f} & -{sn:.3f} \\ {sn:.3f} & {c:.3f} \end{{bmatrix}}\begin{{bmatrix}} {x0c} \\ {x1c} \end{{bmatrix}}",
                        highlights=[
                            StepHighlight(tensor_id="X", coords=c0, linear_index=l0, role="input", group_id="g0", label="x0", value=x0c),
                            StepHighlight(tensor_id="X", coords=c1, linear_index=l1, role="input", group_id="g1", label="x1", value=x1c),
                            StepHighlight(tensor_id="cos_cache", coords=[pid, pi], linear_index=compute_linear_index([pid, pi], inputs[1].shape), role="weight", group_id="g2", label="cos", value=clean_scalar(c, "FLOAT")),
                            StepHighlight(tensor_id="sin_cache", coords=[pid, pi], linear_index=compute_linear_index([pid, pi], inputs[2].shape), role="weight", group_id="g3", label="sin", value=clean_scalar(sn, "FLOAT")),
                            StepHighlight(tensor_id="Y", coords=c0, linear_index=l0, role="output", group_id="g0", label="y0", value=y0c),
                            StepHighlight(tensor_id="Y", coords=c1, linear_index=l1, role="output", group_id="g1", label="y1", value=y1c),
                        ],
                        writes=[
                            StepWrite(tensor_id="Y", coords=c0, linear_index=l0, value=y0c, mode="set", group_id="g0", label="y0"),
                            StepWrite(tensor_id="Y", coords=c1, linear_index=l1, value=y1c, mode="set", group_id="g1", label="y1"),
                        ],
                    )
                )
        return steps, TraceMap(entries=trace_entries), False, "", {"total_steps_estimated": len(pairs)}

    def explain(self, inputs: list[TensorData], outputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ExplainPayload:
        return ExplainPayload(
            principle_zh="RoPE（旋转位置编码）将 head 向量拆成 d/2 对二维平面坐标，随位置 pos 施加正交旋转矩阵，使 Q·K 内积自然仅依赖相对位置差 (m - n)。",
            formulas_latex=[r"R_\theta(x_0, x_1) = (x_0\cos\theta - x_1\sin\theta,\; x_0\sin\theta + x_1\cos\theta)"],
            shape_derivation_zh=f"X {inputs[0].shape} → Y {outputs[0].shape}",
            dtype_rules_zh=f"保持 {inputs[0].dtype}",
            param_stats=ParamStats(input_elements=inputs[0].size, output_elements=outputs[0].size, estimated_macs=inputs[0].size * 2),
            code_numpy="# y0 = x0 * cos - x1 * sin; y1 = x0 * sin + x1 * cos",
            code_pytorch="# apply_rotary_pos_emb",
            code_cpp="// pairwise 2D rotation",
            onnx_doc_url="https://onnx.ai/onnx/operators/onnx__RotaryEmbedding.html",
            deployment_notes_zh="LLaMA / Qwen 系列使用 half-split (interleaved=0)，部分模型使用 interleaved=1；部署时务必检查 cos/sin cache 排列约定。",
        )
