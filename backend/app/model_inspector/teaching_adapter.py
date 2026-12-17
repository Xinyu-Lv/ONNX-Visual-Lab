"""Adapts a real ONNX graph node into a faithful teaching simulation or explains why not."""

from __future__ import annotations

from ..core.registry import get_operator
from ..core.types import NodeDetailDTO, TeachingAdaptationDTO


def adapt_node_to_teaching(node_detail: NodeDetailDTO) -> TeachingAdaptationDTO:
    if node_detail.domain not in ("", "ai.onnx"):
        return TeachingAdaptationDTO(
            can_teach=False,
            can_preserve_semantics=False,
            reason_zh=f"节点 {node_detail.op_type} 属于自定义/扩展域 '{node_detail.domain}'，当前仅展示原始结构与属性，不伪造教学动画。",
            downscaled=False,
            substitutions=[],
            simulation=None,
        )

    op = get_operator(node_detail.op_type)
    if op is None:
        return TeachingAdaptationDTO(
            can_teach=False,
            can_preserve_semantics=False,
            reason_zh=f"算子 {node_detail.op_type} 尚未在第一阶段算子实验室实现逐元素动态动画（状态：仅说明）。您可查看真实节点的 Shape、属性与 Schema 规范。",
            downscaled=False,
            substitutions=[],
            simulation=None,
        )

    return op.adapt_from_node(node_detail)
