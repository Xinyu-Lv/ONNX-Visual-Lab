"""SpaceToDepth operator implementation (inverse of DCR DepthToSpace)."""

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
class SpaceToDepthOperator(BaseOperator):
    def metadata(self) -> OperatorMetadata:
        return OperatorMetadata(
            op_type="SpaceToDepth",
            zh_name="空间转深度",
            aliases=["PixelUnshuffle", "空间转通道", "下采样重排", "S2D"],
            categories=["形状与重排"],
            summary_zh="将高宽空间中每块 blocksize×blocksize 的像素拆开，依次叠入通道维度；是 DepthToSpace (DCR) 的严格逆变换。",
            support_status="demo",
            default_opset=13,
            min_opset=1,
            attr_schemas=[
                AttrSchema(
                    name="blocksize",
                    type="int",
                    default=2,
                    required=True,
                    min_value=1,
                    max_value=8,
                    description_zh="空间分块大小，要求 H 和 W 均能被 blocksize 整除。",
                ),
            ],
            presets=[
                PresetInfo(
                    id="roundtrip_4x4",
                    name_zh="往返验证 [1,1,4,4] → [1,4,2,2]",
                    description_zh="直接以 DepthToSpace 的 4×4 输出作为输入，blocksize=2，还原回 1~16 的 [1,4,2,2] 四通道张量。",
                ),
                PresetInfo(
                    id="two_ch_2x2",
                    name_zh="双通道 2×2 [1,2,2,2] → [1,8,1,1]",
                    description_zh="演示多输入通道下块内偏移 (bh, bw) 与输入通道 c_in 如何组合成输出通道索引。",
                ),
            ],
            supports_bias=False,
            view_hints={"primary_view": "spatial_channels", "supports_bidirectional_trace": True},
        )

    def default_inputs(self, preset_id: str | None = None) -> tuple[list[TensorData], dict[str, Any], int]:
        if preset_id == "two_ch_2x2":
            arr = np.arange(1, 9, dtype=np.float32).reshape(1, 2, 2, 2)
            return (
                [ndarray_to_tensor_data("X", arr, "FLOAT", "input", "输入特征图 [N, C, H, W]")],
                {"blocksize": 2},
                13,
            )
        # Exact output of DepthToSpace default preset for round-trip verification
        arr = np.array(
            [
                [
                    [
                        [1, 5, 2, 6],
                        [9, 13, 10, 14],
                        [3, 7, 4, 8],
                        [11, 15, 12, 16],
                    ]
                ]
            ],
            dtype=np.float32,
        )
        return (
            [ndarray_to_tensor_data("X", arr, "FLOAT", "input", "输入特征图（与 DepthToSpace 输出一致，用于往返验证）")],
            {"blocksize": 2},
            13,
        )

    def validate(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ValidationResult:
        errors: list[FieldError] = []
        if not inputs:
            errors.append(FieldError(field="inputs.X", message_zh="缺少输入张量 X。"))
            return ValidationResult(valid=False, errors=errors)

        x = inputs[0]
        if len(x.shape) != 4:
            errors.append(
                FieldError(
                    field="inputs.X.shape",
                    message_zh=f"SpaceToDepth 要求 4D 输入 [N, C, H, W]，当前为 {x.shape}。",
                    suggestion_zh="请改为形如 [1, 1, 4, 4] 的 4 维形状。",
                )
            )
        if any(d <= 0 for d in x.shape):
            errors.append(FieldError(field="inputs.X.shape", message_zh="各维度必须大于 0。"))

        bs = attrs.get("blocksize", 2)
        if not isinstance(bs, int) or isinstance(bs, bool) or bs < 1:
            errors.append(
                FieldError(
                    field="attrs.blocksize",
                    message_zh=f"blocksize={bs} 非法：必须为 >= 1 的整数。",
                    suggestion_zh="建议设置 blocksize=2。",
                )
            )
        elif len(x.shape) == 4 and x.shape[2] > 0 and x.shape[3] > 0:
            _, _, h, w = x.shape
            if h % bs != 0 or w % bs != 0:
                errors.append(
                    FieldError(
                        field="inputs.X.shape",
                        message_zh=f"空间尺寸 H={h}, W={w} 不能同时被 blocksize={bs} 整除。",
                        suggestion_zh=f"请将 H 和 W 调整为 {bs} 的整数倍。",
                    )
                )
        return ValidationResult(valid=len(errors) == 0, errors=errors)

    def infer_shape(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> dict[str, Any]:
        n, c, h, w = inputs[0].shape
        bs = int(attrs.get("blocksize", 2))
        return {
            "output_shapes": [[n, c * bs * bs, h // bs, w // bs]],
            "derivation_zh": f"输入 [{n},{c},{h},{w}]，blocksize={bs}：C_out={c}×{bs}²={c*bs*bs}，H_out={h}/{bs}={h//bs}，W_out={w}/{bs}={w//bs}。",
        }

    def compute(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> list[TensorData]:
        x_td = inputs[0]
        arr = tensor_data_to_ndarray(x_td)
        n, c, h, w = arr.shape
        bs = int(attrs.get("blocksize", 2))
        # ONNX SpaceToDepth spec (DCR order):
        # [N, C, H/bs, bs, W/bs, bs] -> transpose [0, 3, 5, 1, 2, 4] -> [N, bs*bs*C, H/bs, W/bs]
        tmp = arr.reshape(n, c, h // bs, bs, w // bs, bs)
        tmp = np.transpose(tmp, (0, 3, 5, 1, 2, 4))
        out = tmp.reshape(n, c * bs * bs, h // bs, w // bs)
        return [ndarray_to_tensor_data("Y", out, x_td.dtype, "output", "折叠到通道维度的输出特征图")]

    def generate_steps(
        self,
        inputs: list[TensorData],
        outputs: list[TensorData],
        attrs: dict[str, Any],
        opset: int,
    ) -> tuple[list[AnimationStep], TraceMap, bool, str, dict[str, Any]]:
        x_td, y_td = inputs[0], outputs[0]
        x_arr = tensor_data_to_ndarray(x_td)
        y_arr = tensor_data_to_ndarray(y_td)
        n, c_in, _, _ = x_arr.shape
        _, c_out, h_out, w_out = y_arr.shape
        bs = int(attrs.get("blocksize", 2))

        trace_entries: dict[str, TraceEntry] = {}
        for ni in range(n):
            for ci in range(c_in):
                for ho in range(h_out):
                    for wo in range(w_out):
                        for bh in range(bs):
                            for bw in range(bs):
                                hi = ho * bs + bh
                                wi = wo * bs + bw
                                co = (bh * bs + bw) * c_in + ci
                                in_c = [ni, ci, hi, wi]
                                out_c = [ni, co, ho, wo]
                                val = clean_scalar(y_arr[ni, co, ho, wo], y_td.dtype)
                                in_lin = compute_linear_index(in_c, x_td.shape)
                                out_lin = compute_linear_index(out_c, y_td.shape)
                                rule = f"c_out = (bh×{bs}+bw)×{c_in}+c_in = ({bh}×{bs}+{bw})×{c_in}+{ci} = {co}"

                                out_k = trace_key("Y", out_c)
                                in_k = trace_key("X", in_c)
                                trace_entries[out_k] = TraceEntry(
                                    key=out_k,
                                    tensor_id="Y",
                                    coords=out_c,
                                    linear_index=out_lin,
                                    value=val,
                                    sources=[TraceRef(tensor_id="X", coords=in_c, linear_index=in_lin, value=val, role="input", note_zh=rule)],
                                    formula_zh=f"Y[{ni},{co},{ho},{wo}] ← X[{ni},{ci},{hi},{wi}] = {val} ({rule})",
                                )
                                trace_entries[in_k] = TraceEntry(
                                    key=in_k,
                                    tensor_id="X",
                                    coords=in_c,
                                    linear_index=in_lin,
                                    value=val,
                                    targets=[TraceRef(tensor_id="Y", coords=out_c, linear_index=out_lin, value=val, role="output", note_zh=rule)],
                                    formula_zh=f"X[{ni},{ci},{hi},{wi}] → Y[{ni},{co},{ho},{wo}] = {val} ({rule})",
                                )

        steps: list[AnimationStep] = []
        total_est = n * c_in * h_out * w_out
        truncated = False
        trunc_note = ""
        step_idx = 0

        for ni in range(n):
            for ho in range(h_out):
                for wo in range(w_out):
                    for ci in range(c_in):
                        if len(steps) >= MAX_ANIMATION_STEPS:
                            truncated = True
                            trunc_note = f"总步数 {total_est} 超过 {MAX_ANIMATION_STEPS}，已截断步骤列表。"
                            break
                        highlights: list[StepHighlight] = []
                        writes: list[StepWrite] = []
                        transfers: list[StepTransfer] = []
                        pairs: list[str] = []
                        slot = 0
                        for bh in range(bs):
                            for bw in range(bs):
                                hi = ho * bs + bh
                                wi = wo * bs + bw
                                co = (bh * bs + bw) * c_in + ci
                                in_c = [ni, ci, hi, wi]
                                out_c = [ni, co, ho, wo]
                                val = clean_scalar(x_arr[ni, ci, hi, wi], x_td.dtype)
                                gid = f"g{slot % 4}"
                                badge = f"#{slot + 1}"
                                pairs.append(f"({bh},{bw})→C{co}:{val}")
                                highlights.append(StepHighlight(tensor_id="X", coords=in_c, linear_index=compute_linear_index(in_c, x_td.shape), role="input", group_id=gid, label=badge, value=val))
                                highlights.append(StepHighlight(tensor_id="Y", coords=out_c, linear_index=compute_linear_index(out_c, y_td.shape), role="output", group_id=gid, label=badge, value=val))
                                writes.append(StepWrite(tensor_id="Y", coords=out_c, linear_index=compute_linear_index(out_c, y_td.shape), value=val, mode="set", group_id=gid, label=badge))
                                transfers.append(StepTransfer(from_tensor="X", from_coords=in_c, to_tensor="Y", to_coords=out_c, group_id=gid, label=badge, value=val))
                                slot += 1

                        steps.append(
                            AnimationStep(
                                index=step_idx,
                                title_zh=f"拆分输入 C{ci} 空间块 [{ho*bs}:{ho*bs+bs}, {wo*bs}:{wo*bs+bs}] 至输出坐标 ({ho}, {wo})",
                                description_zh=f"块内偏移 (bh, bw) 按行主序映射到输出通道：{', '.join(pairs)}。",
                                formula_latex=rf"Y[{ni}, (b_h\cdot {bs}+b_w)\cdot {c_in}+{ci}, {ho}, {wo}] = X[{ni}, {ci}, {ho}\cdot {bs}+b_h, {wo}\cdot {bs}+b_w]",
                                highlights=highlights,
                                writes=writes,
                                transfers=transfers,
                            )
                        )
                        step_idx += 1
                    if truncated:
                        break
                if truncated:
                    break
            if truncated:
                break

        return steps, TraceMap(entries=trace_entries), truncated, trunc_note, {"total_steps_estimated": total_est}

    def explain(self, inputs: list[TensorData], outputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ExplainPayload:
        x_td, y_td = inputs[0], outputs[0]
        bs = int(attrs.get("blocksize", 2))
        n, c, h, w = x_td.shape
        return ExplainPayload(
            principle_zh=(
                "SpaceToDepth 将空间维中的局部 blocksize×blocksize 小块展开并拼入通道维，是无损空间降采样（Focus / Reorg 层常见操作），"
                "并且与 ONNX DepthToSpace 的 DCR 模式互为严格逆运算。"
            ),
            formulas_latex=[
                r"Y[n, (b_h \cdot b + b_w)\cdot C_{in} + c_{in}, h_o, w_o] = X[n, c_{in}, h_o \cdot b + b_h, w_o \cdot b + b_w]"
            ],
            shape_derivation_zh=f"X [{n},{c},{h},{w}] --(blocksize={bs})--> Y [{n},{c*bs*bs},{h//bs},{w//bs}]",
            dtype_rules_zh=f"保持输入 dtype ({x_td.dtype}) 不变，零算术舍入。",
            param_stats=ParamStats(input_elements=x_td.size, output_elements=y_td.size, trainable_params=0, estimated_macs=0),
            code_numpy=(
                f"import numpy as np\n"
                f"def space_to_depth(x, blocksize={bs}):\n"
                f"    n, c, h, w = x.shape\n"
                f"    x = x.reshape(n, c, h // blocksize, blocksize, w // blocksize, blocksize)\n"
                f"    x = x.transpose(0, 3, 5, 1, 2, 4)\n"
                f"    return x.reshape(n, c * blocksize * blocksize, h // blocksize, w // blocksize)"
            ),
            code_pytorch=(
                f"import torch\n"
                f"# 注意：PyTorch PixelUnshuffle 输出通道顺序对应 CRD 逆过程；ONNX SpaceToDepth 对应 DCR 逆过程\n"
                f"# 若需与 ONNX SpaceToDepth 完全一致，需显式按 (0,3,5,1,2,4) 维度置换"
            ),
            code_cpp=(
                f"// ONNX SpaceToDepth (DCR 顺序)\n"
                f"int co = (bh * bs + bw) * C_in + ci;\n"
                f"Y[n][co][ho][wo] = X[n][ci][ho * bs + bh][wo * bs + bw];"
            ),
            onnx_doc_url="https://onnx.ai/onnx/operators/onnx__SpaceToDepth.html",
            deployment_notes_zh=(
                "端侧部署提示：YOLOv5 Focus 或高分特征下采样常导出为 Slice+Concat 或 SpaceToDepth。"
                "在 RKNN 上请注意部分版本对 SpaceToDepth 会回退 CPU 或拆分为 Reshape+Transpose。"
            ),
        )

    def adapt_from_node(self, node_detail: NodeDetailDTO) -> TeachingAdaptationDTO:
        bs = 2
        for a in node_detail.attributes:
            if a.name == "blocksize" and a.value is not None:
                bs = int(a.value)
        h_w = bs * 2 if bs <= 3 else bs
        arr = np.arange(1, h_w * h_w + 1, dtype=np.float32).reshape(1, 1, h_w, h_w)
        td = ndarray_to_tensor_data("X", arr, "FLOAT", "input", "缩小教学输入")
        sim = self.simulate(inputs=[td], attrs={"blocksize": bs}, opset=node_detail.opset)
        orig_in = node_detail.inputs[0].shape if node_detail.inputs else []
        subs = []
        if orig_in and orig_in != [1, 1, h_w, h_w]:
            subs.append(TeachingSubstitution(item="输入形状", original=str(orig_in), adapted=str([1, 1, h_w, h_w]), reason_zh=f"保留 blocksize={bs} 分块规则，缩小空间与通道尺寸以清晰观察块拆分。"))
        return TeachingAdaptationDTO(can_teach=True, can_preserve_semantics=True, reason_zh=f"已适配 SpaceToDepth (blocksize={bs}) 教学实例。", downscaled=bool(subs), substitutions=subs, simulation=sim)
