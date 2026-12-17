"""Reshape operator implementation with 1D logical-order unfolding & regrouping steps."""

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


def resolve_reshape_target(
    in_shape: list[int],
    target_spec: list[int],
    allowzero: int = 0,
    opset: int = 19,
) -> tuple[list[int] | None, str | None, str | None]:
    """Resolve ONNX Reshape target shape including 0 and -1 semantics.
    Returns (resolved_shape, error_field, error_msg_zh).
    """
    if len(target_spec) == 0:
        in_total = int(np.prod(in_shape)) if in_shape else 1
        if in_total != 1:
            return None, "inputs.shape", f"目标形状为空（标量）要求元素总数为 1，但输入元素总数为 {in_total}。"
        return [], None, None

    in_total = int(np.prod(in_shape)) if in_shape else 1
    out: list[int] = []
    neg_idx = -1

    for idx, dim in enumerate(target_spec):
        if dim == -1:
            if neg_idx != -1:
                return None, "inputs.shape", "目标 shape 中最多只能出现一个 -1（未知自动推导维）。"
            neg_idx = idx
            out.append(-1)
        elif dim < -1:
            return None, "inputs.shape", f"目标 shape 第 {idx} 维出现非法负数 {dim}（仅允许 -1 表示自动推导）。"
        elif dim == 0:
            if allowzero == 1 and opset >= 14:
                out.append(0)
            else:
                if idx >= len(in_shape):
                    return None, "inputs.shape", f"目标 shape 第 {idx} 维为 0（复制输入对应维），但超出输入秩 {len(in_shape)}。"
                out.append(int(in_shape[idx]))
        else:
            out.append(int(dim))

    if neg_idx != -1:
        known_prod = 1
        for i, d in enumerate(out):
            if i != neg_idx:
                known_prod *= d
        if known_prod == 0:
            if in_total == 0:
                return None, "inputs.shape", "已知维度乘积为 0 且输入元素数为 0，无法唯一反推 -1 维度。"
            return None, "inputs.shape", f"已知维度乘积为 0，无法整除输入元素总数 {in_total}。"
        if in_total % known_prod != 0:
            return None, "inputs.shape", f"输入元素总数 {in_total} 不能被已知目标维度乘积 {known_prod} 整除，无法推导 -1。"
        out[neg_idx] = in_total // known_prod
    else:
        out_total = int(np.prod(out))
        if out_total != in_total:
            return None, "inputs.shape", f"形状元素总数不一致：输入元素数为 {in_total}，目标形状 {out} 元素数为 {out_total}。"

    return out, None, None


@register_operator
class ReshapeOperator(BaseOperator):
    def metadata(self) -> OperatorMetadata:
        return OperatorMetadata(
            op_type="Reshape",
            zh_name="形状重塑",
            aliases=["reshape", "view", "变形", "重塑", "维度变换"],
            categories=["形状与重排"],
            summary_zh="保持逻辑一维线性顺序不变，按目标 shape 重新分组张量维度；支持 -1 自动推导与 0 复制对应维。",
            support_status="demo",
            default_opset=19,
            min_opset=1,
            attr_schemas=[
                AttrSchema(
                    name="allowzero",
                    type="int",
                    default=0,
                    required=False,
                    options=[0, 1],
                    description_zh="Opset 14+ 引入：0 表示 target 中的 0 复制输入同位置维度；1 表示保持真正的 0 维。",
                ),
            ],
            presets=[
                PresetInfo(
                    id="1x1x4x4_to_1x4x2x2",
                    name_zh="经典展开重排 [1,1,4,4] → [1,4,2,2]",
                    description_zh="1~16 先展开成一维逻辑序列，再重新切分为 4 通道 2×2；对比 DepthToSpace 结果。",
                ),
                PresetInfo(
                    id="reverse_to_1x1x4x4",
                    name_zh="一键还原 [1,4,2,2] → [1,1,4,4]",
                    description_zh="将四通道 2×2 重新恢复为单通道 4×4，验证逻辑线性顺序始终不变。",
                ),
                PresetInfo(
                    id="auto_infer_neg1_zero",
                    name_zh="动态占位推导 [2,3,4] → [0,-1,2]",
                    description_zh="展示 allowzero=0 时 0 复制第 0 维 (2)，-1 自动反推为 6。",
                ),
            ],
            supports_bias=False,
            view_hints={"primary_view": "reshape_linear", "supports_bidirectional_trace": True},
        )

    def default_inputs(self, preset_id: str | None = None) -> tuple[list[TensorData], dict[str, Any], int]:
        if preset_id == "reverse_to_1x1x4x4":
            data = np.arange(1, 17, dtype=np.float32).reshape(1, 4, 2, 2)
            shape_t = np.array([1, 1, 4, 4], dtype=np.int64)
        elif preset_id == "auto_infer_neg1_zero":
            data = np.arange(1, 25, dtype=np.float32).reshape(2, 3, 4)
            shape_t = np.array([0, -1, 2], dtype=np.int64)
        else:
            data = np.arange(1, 17, dtype=np.float32).reshape(1, 1, 4, 4)
            shape_t = np.array([1, 4, 2, 2], dtype=np.int64)

        return (
            [
                ndarray_to_tensor_data("data", data, "FLOAT", "input", "待重塑的数据张量"),
                ndarray_to_tensor_data("shape", shape_t, "INT64", "input", "目标形状一维 INT64 向量"),
            ],
            {"allowzero": 0},
            19,
        )

    def validate(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ValidationResult:
        errors: list[FieldError] = []
        if len(inputs) < 2:
            errors.append(FieldError(field="inputs", message_zh="Reshape 需要两个输入：data 和目标 shape 向量。"))
            return ValidationResult(valid=False, errors=errors)

        data_td, shape_td = inputs[0], inputs[1]
        if any(d < 0 for d in data_td.shape):
            errors.append(FieldError(field="inputs.data.shape", message_zh="输入 data 形状不能包含负数。"))

        if len(shape_td.shape) != 1:
            errors.append(
                FieldError(
                    field="inputs.shape.shape",
                    message_zh=f"目标 shape 必须是一维向量，当前维度为 {shape_td.shape}。",
                    suggestion_zh="请传入一维整数列表，例如 [1, 4, 2, 2]。",
                )
            )
            return ValidationResult(valid=False, errors=errors)

        allowzero = int(attrs.get("allowzero", 0))
        if allowzero not in (0, 1):
            errors.append(FieldError(field="attrs.allowzero", message_zh="allowzero 仅支持 0 或 1。"))
        if allowzero == 1 and opset < 14:
            errors.append(FieldError(field="attrs.allowzero", message_zh=f"allowzero=1 需要 Opset 14+（当前 Opset={opset}）。"))

        target_spec = [int(x) for x in shape_td.flat]
        _, err_field, err_msg = resolve_reshape_target(data_td.shape, target_spec, allowzero=allowzero, opset=opset)
        if err_msg:
            errors.append(
                FieldError(
                    field=err_field or "inputs.shape",
                    message_zh=err_msg,
                    suggestion_zh=f"输入共 {data_td.size} 个元素，请确保目标各维乘积等于 {data_td.size}（或使用一个 -1）。",
                )
            )
        return ValidationResult(valid=len(errors) == 0, errors=errors)

    def infer_shape(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> dict[str, Any]:
        in_shape = inputs[0].shape
        target_spec = [int(x) for x in inputs[1].flat]
        allowzero = int(attrs.get("allowzero", 0))
        out_shape, _, _ = resolve_reshape_target(in_shape, target_spec, allowzero=allowzero, opset=opset)
        assert out_shape is not None
        return {
            "output_shapes": [out_shape],
            "derivation_zh": f"输入 {in_shape}（共 {inputs[0].size} 元素），目标规则 {target_spec}（allowzero={allowzero}）→ 实际输出形状 {out_shape}。",
        }

    def compute(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> list[TensorData]:
        data_td, shape_td = inputs[0], inputs[1]
        arr = tensor_data_to_ndarray(data_td)
        allowzero = int(attrs.get("allowzero", 0))
        out_shape, _, _ = resolve_reshape_target(data_td.shape, [int(x) for x in shape_td.flat], allowzero=allowzero, opset=opset)
        assert out_shape is not None
        out_arr = np.reshape(arr, out_shape)
        return [ndarray_to_tensor_data("reshaped", out_arr, data_td.dtype, "output", "重塑后的输出张量")]

    def generate_steps(
        self,
        inputs: list[TensorData],
        outputs: list[TensorData],
        attrs: dict[str, Any],
        opset: int,
    ) -> tuple[list[AnimationStep], TraceMap, bool, str, dict[str, Any]]:
        in_td, out_td = inputs[0], outputs[0]
        total = in_td.size
        linear_td = TensorData(
            name="linear",
            shape=[total],
            dtype=in_td.dtype,
            role="intermediate",
            data=list(in_td.flat),
            flat=list(in_td.flat),
            size=total,
            description_zh="逻辑一维行主序线性序列",
        )

        trace_entries: dict[str, TraceEntry] = {}
        for lin in range(total):
            in_c = coords_from_linear(lin, in_td.shape)
            out_c = coords_from_linear(lin, out_td.shape)
            val = clean_scalar(in_td.flat[lin], in_td.dtype)
            in_k = trace_key("data", in_c)
            out_k = trace_key("reshaped", out_c)
            lin_k = trace_key("linear", [lin])
            note = f"逻辑线性索引 linear_idx = {lin} 保持不变"
            trace_entries[out_k] = TraceEntry(
                key=out_k,
                tensor_id="reshaped",
                coords=out_c,
                linear_index=lin,
                value=val,
                sources=[
                    TraceRef(tensor_id="data", coords=in_c, linear_index=lin, value=val, role="input", note_zh=note),
                    TraceRef(tensor_id="linear", coords=[lin], linear_index=lin, value=val, role="intermediate", note_zh=note),
                ],
                formula_zh=f"Y{out_c} ← linear[{lin}] ← X{in_c} = {val}",
            )
            trace_entries[in_k] = TraceEntry(
                key=in_k,
                tensor_id="data",
                coords=in_c,
                linear_index=lin,
                value=val,
                targets=[
                    TraceRef(tensor_id="linear", coords=[lin], linear_index=lin, value=val, role="intermediate", note_zh=note),
                    TraceRef(tensor_id="reshaped", coords=out_c, linear_index=lin, value=val, role="output", note_zh=note),
                ],
                formula_zh=f"X{in_c} → linear[{lin}] → Y{out_c} = {val}",
            )
            trace_entries[lin_k] = TraceEntry(
                key=lin_k,
                tensor_id="linear",
                coords=[lin],
                linear_index=lin,
                value=val,
                sources=[TraceRef(tensor_id="data", coords=in_c, linear_index=lin, value=val, role="input", note_zh=note)],
                targets=[TraceRef(tensor_id="reshaped", coords=out_c, linear_index=lin, value=val, role="output", note_zh=note)],
                formula_zh=f"linear[{lin}] 连接 X{in_c} 与 Y{out_c} (值={val})",
            )

        steps: list[AnimationStep] = []
        # If small (<= 48), show 16 unfold steps + 16 regroup steps (total 32 <= 128); otherwise group in chunks
        chunk_size = 1 if total <= 48 else max(1, (total + 31) // 32)
        total_est = ((total + chunk_size - 1) // chunk_size) * 2
        truncated = False
        trunc_note = ""

        # Phase 1: Unfold input -> 1D logical sequence
        for start in range(0, total, chunk_size):
            if len(steps) >= MAX_ANIMATION_STEPS:
                truncated = True
                break
            end = min(total, start + chunk_size)
            hl: list[StepHighlight] = []
            wr: list[StepWrite] = []
            tr: list[StepTransfer] = []
            desc_parts = []
            for idx_offset, lin in enumerate(range(start, end)):
                in_c = coords_from_linear(lin, in_td.shape)
                val = clean_scalar(in_td.flat[lin], in_td.dtype)
                gid = f"g{idx_offset % 4}"
                badge = f"#{lin}"
                hl.append(StepHighlight(tensor_id="data", coords=in_c, linear_index=lin, role="input", group_id=gid, label=badge, value=val))
                hl.append(StepHighlight(tensor_id="linear", coords=[lin], linear_index=lin, role="intermediate", group_id=gid, label=badge, value=val))
                wr.append(StepWrite(tensor_id="linear", coords=[lin], linear_index=lin, value=val, mode="set", group_id=gid, label=badge))
                tr.append(StepTransfer(from_tensor="data", from_coords=in_c, to_tensor="linear", to_coords=[lin], group_id=gid, label=badge, value=val))
                if idx_offset < 3:
                    desc_parts.append(f"X{in_c}→[{lin}]={val}")
            steps.append(
                AnimationStep(
                    index=len(steps),
                    title_zh=f"阶段一（展开为逻辑一维序列）：索引 {start}" + (f"~{end-1}" if end - start > 1 else ""),
                    description_zh=f"按 C-order（最后一维最先变化）读取并存入逻辑一维缓冲区：{', '.join(desc_parts)}。",
                    formula_latex=rf"\text{{linear}}[{start}] = X{coords_from_linear(start, in_td.shape)} = {in_td.flat[start]}",
                    highlights=hl,
                    writes=wr,
                    transfers=tr,
                )
            )

        # Phase 2: Regroup 1D logical sequence -> output shape
        for start in range(0, total, chunk_size):
            if len(steps) >= MAX_ANIMATION_STEPS:
                truncated = True
                trunc_note = f"总步骤数 {total_est} 超过上限 {MAX_ANIMATION_STEPS}，已截取前 {MAX_ANIMATION_STEPS} 步。"
                break
            end = min(total, start + chunk_size)
            hl = []
            wr = []
            tr = []
            desc_parts = []
            for idx_offset, lin in enumerate(range(start, end)):
                in_c = coords_from_linear(lin, in_td.shape)
                out_c = coords_from_linear(lin, out_td.shape)
                val = clean_scalar(out_td.flat[lin], out_td.dtype)
                gid = f"g{idx_offset % 4}"
                badge = f"#{lin}"
                hl.append(StepHighlight(tensor_id="linear", coords=[lin], linear_index=lin, role="intermediate", group_id=gid, label=badge, value=val))
                hl.append(StepHighlight(tensor_id="reshaped", coords=out_c, linear_index=lin, role="output", group_id=gid, label=badge, value=val))
                hl.append(StepHighlight(tensor_id="data", coords=in_c, linear_index=lin, role="input", group_id=gid, label=badge, value=val))
                wr.append(StepWrite(tensor_id="reshaped", coords=out_c, linear_index=lin, value=val, mode="set", group_id=gid, label=badge))
                tr.append(StepTransfer(from_tensor="linear", from_coords=[lin], to_tensor="reshaped", to_coords=out_c, group_id=gid, label=badge, value=val))
                if idx_offset < 3:
                    desc_parts.append(f"[{lin}]→Y{out_c}={val}")
            steps.append(
                AnimationStep(
                    index=len(steps),
                    title_zh=f"阶段二（按新形状重新分组）：索引 {start}" + (f"~{end-1}" if end - start > 1 else ""),
                    description_zh=f"保持逻辑线性索引不变，切分写入新坐标：{', '.join(desc_parts)}。",
                    formula_latex=rf"Y{coords_from_linear(start, out_td.shape)} = \text{{linear}}[{start}] = X{coords_from_linear(start, in_td.shape)}",
                    highlights=hl,
                    writes=wr,
                    transfers=tr,
                )
            )

        extra = {
            "total_steps_estimated": total_est,
            "intermediate_tensors": [linear_td.model_dump()],
        }
        return steps, TraceMap(entries=trace_entries), truncated, trunc_note, extra

    def explain(self, inputs: list[TensorData], outputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ExplainPayload:
        in_td, shape_td, out_td = inputs[0], inputs[1], outputs[0]
        return ExplainPayload(
            principle_zh=(
                "Reshape（形状重塑）在逻辑层面保持张量按 C-order（行主序 / 最后一维最连续）展开后的一维元素序列完全不变，"
                "仅改变各维度的步长（stride）与坐标分组方式。\n"
                "重要提示：切勿把“逻辑顺序不变”等同于“硬件上一定零拷贝”！"
                "在 RK3588 / RK1820 等 NPU 上，特征图往往以分块打包格式（如 NC1HWC2、NCHW32c）存储；"
                "当 Reshape 跨越通道与空间边界（例如 [1,1,4,4]→[1,4,2,2] 或 [1,1,136,176]→[1,32,34,22]）时，"
                "硬件可能必须执行打包/解包（repack）或先转为线性排布再重组。"
            ),
            formulas_latex=[
                r"\text{linear}(i_0, \dots, i_{r-1}) = \sum_{k=0}^{r-1} i_k \prod_{m=k+1}^{r-1} D_m",
                r"Y[\text{coords}_{out}(\ell)] = X[\text{coords}_{in}(\ell)],\quad \forall \ell \in [0, N_{total}-1]",
            ],
            shape_derivation_zh=f"data {in_td.shape} + target {shape_td.flat} → reshaped {out_td.shape}",
            dtype_rules_zh=f"输出 dtype 与输入 data 一致（{in_td.dtype}），目标 shape 向量为 INT64。",
            param_stats=ParamStats(input_elements=in_td.size, output_elements=out_td.size, trainable_params=0, estimated_macs=0),
            code_numpy=(
                f"import numpy as np\n"
                f"y = np.reshape(x, {out_td.shape})  # 注意与 Transpose 区分：Reshape 不交换轴的物理顺序"
            ),
            code_pytorch=(
                f"import torch\n"
                f"y = x.reshape({out_td.shape})"
            ),
            code_cpp=(
                f"// 逻辑线性索引完全等价\n"
                f"for (size_t idx = 0; idx < total_elements; ++idx) {{\n"
                f"    out_linear[idx] = in_linear[idx];\n"
                f"}}"
            ),
            onnx_doc_url="https://onnx.ai/onnx/operators/onnx__Reshape.html",
            deployment_notes_zh=(
                "端侧部署提示（RK3588 / RK1820）：\n"
                "1. 逻辑顺序不变 ≠ NPU 上一定零拷贝：若张量处于 NC1HWC2 分块内存格式，跨通道-空间维度的 Reshape 可能需要内存重排。\n"
                "2. 请注意区分 Reshape 与 DepthToSpace：虽然 [1,4,2,2] 和 [1,1,4,4] 元素总数相同，但 DepthToSpace 会把通道像素交织排进空间，而 Reshape 只是按行拉平后分段（会导致空间条纹错位）。"
            ),
        )

    def adapt_from_node(self, node_detail: NodeDetailDTO) -> TeachingAdaptationDTO:
        allowzero = 0
        for a in node_detail.attributes:
            if a.name == "allowzero" and a.value is not None:
                allowzero = int(a.value)
        orig_in = node_detail.inputs[0].shape if node_detail.inputs else []
        orig_out = node_detail.outputs[0].shape if node_detail.outputs else []
        if all(isinstance(d, int) and d > 0 for d in orig_in) and all(isinstance(d, int) and d > 0 for d in orig_out) and int(np.prod(orig_in)) <= 32:
            arr = np.arange(1, int(np.prod(orig_in)) + 1, dtype=np.float32).reshape(orig_in)
            shape_t = np.array(orig_out, dtype=np.int64)
            sim = self.simulate(
                inputs=[ndarray_to_tensor_data("data", arr, "FLOAT", "input"), ndarray_to_tensor_data("shape", shape_t, "INT64", "input")],
                attrs={"allowzero": allowzero},
                opset=node_detail.opset,
            )
            return TeachingAdaptationDTO(can_teach=True, can_preserve_semantics=True, reason_zh="原尺寸较小，已直接按原节点形状生成教学动画。", downscaled=False, substitutions=[], simulation=sim)

        # Otherwise use classic [1,1,4,4] -> [1,4,2,2]
        sim = self.simulate(attrs={"allowzero": allowzero}, opset=node_detail.opset)
        subs = [
            TeachingSubstitution(item="输入与目标形状", original=f"{orig_in} → {orig_out}", adapted="[1,1,4,4] → [1,4,2,2]", reason_zh="原节点张量元素过多（或含动态维），缩为 16 元素的典型 4D 重塑例子以展示逻辑一维序列映射。")
        ]
        return TeachingAdaptationDTO(can_teach=True, can_preserve_semantics=True, reason_zh="已缩为 16 元素教学实例。", downscaled=True, substitutions=subs, simulation=sim)
