"""DepthToSpace (PixelShuffle) operator implementation."""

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
class DepthToSpaceOperator(BaseOperator):
    def metadata(self) -> OperatorMetadata:
        return OperatorMetadata(
            op_type="DepthToSpace",
            zh_name="通道转空间",
            aliases=["深度转空间", "PixelShuffle", "像素重排", "上采样", "DCR", "CRD"],
            categories=["形状与重排", "图像与采样"],
            summary_zh="将通道维度（Depth）中的元素按 blocksize×blocksize 分块重排到高宽空间维度（Space），无计算权重即可实现空间上采样。",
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
                    description_zh="空间放大倍数（同时也是每个输出像素块的高和宽），要求输入通道数 C 能被 blocksize² 整除。",
                ),
                AttrSchema(
                    name="mode",
                    type="string",
                    default="DCR",
                    required=False,
                    options=["DCR", "CRD"],
                    description_zh="通道重排顺序：DCR (Depth-Column-Row，ONNX 默认) 或 CRD (Column-Row-Depth，对应 PyTorch PixelShuffle)。",
                ),
            ],
            presets=[
                PresetInfo(
                    id="dcr_4x2x2",
                    name_zh="经典 4×2×2 → 1×4×4 (DCR)",
                    description_zh="输入 [1,4,2,2] 顺序整数 1~16，blocksize=2，展示 4 通道同一空间坐标落入输出 2×2 方块。",
                ),
                PresetInfo(
                    id="dcr_vs_crd_8",
                    name_zh="多输出通道 DCR/CRD 对比 [1,8,1,1]",
                    description_zh="输入 [1,8,1,1] 数值 1~8，blocksize=2，输出 [1,2,2,2]；可切换 DCR/CRD 观察两模式通道分布差异。",
                ),
            ],
            supports_bias=False,
            view_hints={"primary_view": "spatial_channels", "supports_bidirectional_trace": True},
        )

    def default_inputs(self, preset_id: str | None = None) -> tuple[list[TensorData], dict[str, Any], int]:
        if preset_id == "dcr_vs_crd_8":
            arr = np.arange(1, 9, dtype=np.float32).reshape(1, 8, 1, 1)
            return (
                [ndarray_to_tensor_data("X", arr, "FLOAT", "input", "输入特征图 [N, C, H, W]")],
                {"blocksize": 2, "mode": "DCR"},
                13,
            )
        arr = np.arange(1, 17, dtype=np.float32).reshape(1, 4, 2, 2)
        return (
            [ndarray_to_tensor_data("X", arr, "FLOAT", "input", "输入特征图 [N, C, H, W]")],
            {"blocksize": 2, "mode": "DCR"},
            13,
        )

    def validate(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ValidationResult:
        errors: list[FieldError] = []
        if not inputs:
            errors.append(FieldError(field="inputs.X", message_zh="缺少输入张量 X。", suggestion_zh="请提供 4D 输入张量 [N, C, H, W]。"))
            return ValidationResult(valid=False, errors=errors)

        x = inputs[0]
        if len(x.shape) != 4:
            errors.append(
                FieldError(
                    field="inputs.X.shape",
                    message_zh=f"输入维度非法：当前为 {len(x.shape)} 维 {x.shape}，DepthToSpace 要求严格的 4D 张量 [N, C, H, W]。",
                    suggestion_zh="请调整为形如 [1, 4, 2, 2] 的 4 维形状。",
                )
            )
        if any(d <= 0 for d in x.shape):
            errors.append(
                FieldError(
                    field="inputs.X.shape",
                    message_zh=f"形状各维度必须大于 0，当前为 {x.shape}。",
                    suggestion_zh="将所有维度设为正整数。",
                )
            )

        bs = attrs.get("blocksize", 2)
        if not isinstance(bs, int) or isinstance(bs, bool) or bs < 1:
            errors.append(
                FieldError(
                    field="attrs.blocksize",
                    message_zh=f"blocksize={bs} 非法：必须为大于等于 1 的整数。",
                    suggestion_zh="建议设置 blocksize=2。",
                )
            )
        elif len(x.shape) == 4 and x.shape[1] > 0:
            c = x.shape[1]
            bs2 = bs * bs
            if c % bs2 != 0:
                c_low = max(bs2, (c // bs2) * bs2)
                c_high = c_low + bs2
                errors.append(
                    FieldError(
                        field="inputs.X.shape",
                        message_zh=f"输入非法：C={c} 不能被 blocksize²={bs2} 整除，请改为 {c_low} 或 {c_high}。",
                        suggestion_zh=f"将通道数 C 改为 {bs2} 的整数倍（例如 {c_low} 或 {c_high}），或修改 blocksize。",
                    )
                )

        mode = str(attrs.get("mode", "DCR")).upper()
        if mode not in ("DCR", "CRD"):
            errors.append(
                FieldError(
                    field="attrs.mode",
                    message_zh=f"不支持的重排模式 mode='{mode}'。",
                    suggestion_zh="可选值仅限 DCR 或 CRD。",
                )
            )
        if mode == "CRD" and opset < 11:
            errors.append(
                FieldError(
                    field="attrs.mode",
                    message_zh=f"CRD 模式自 Opset 11 起才被 ONNX 标准支持（当前 Opset={opset}）。",
                    suggestion_zh="将 Opset 提升至 11 及以上，或改用 DCR 模式。",
                )
            )

        return ValidationResult(valid=len(errors) == 0, errors=errors)

    def infer_shape(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> dict[str, Any]:
        n, c, h, w = inputs[0].shape
        bs = int(attrs.get("blocksize", 2))
        c_out = c // (bs * bs)
        h_out = h * bs
        w_out = w * bs
        return {
            "output_shapes": [[n, c_out, h_out, w_out]],
            "derivation_zh": (
                f"输入 [{n}, {c}, {h}, {w}]，blocksize={bs}："
                f"C_out = {c} / {bs}² = {c_out}，H_out = {h} × {bs} = {h_out}，W_out = {w} × {bs} = {w_out}。"
            ),
        }

    def compute(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> list[TensorData]:
        x_td = inputs[0]
        arr = tensor_data_to_ndarray(x_td)
        n, c, h, w = arr.shape
        bs = int(attrs.get("blocksize", 2))
        mode = str(attrs.get("mode", "DCR")).upper()
        c_out = c // (bs * bs)

        if mode == "DCR":
            tmp = arr.reshape(n, bs, bs, c_out, h, w)
            tmp = np.transpose(tmp, (0, 3, 4, 1, 5, 2))
        else:
            tmp = arr.reshape(n, c_out, bs, bs, h, w)
            tmp = np.transpose(tmp, (0, 1, 4, 2, 5, 3))
        out = tmp.reshape(n, c_out, h * bs, w * bs)
        return [ndarray_to_tensor_data("Y", out, x_td.dtype, "output", "重排后的空间输出特征图")]

    def generate_steps(
        self,
        inputs: list[TensorData],
        outputs: list[TensorData],
        attrs: dict[str, Any],
        opset: int,
    ) -> tuple[list[AnimationStep], TraceMap, bool, str, dict[str, Any]]:
        x_td = inputs[0]
        y_td = outputs[0]
        x_arr = tensor_data_to_ndarray(x_td)
        y_arr = tensor_data_to_ndarray(y_td)
        n, c_in, h_in, w_in = x_arr.shape
        _, c_out, h_out, w_out = y_arr.shape
        bs = int(attrs.get("blocksize", 2))
        mode = str(attrs.get("mode", "DCR")).upper()

        trace_entries: dict[str, TraceEntry] = {}
        # Build complete bidirectional trace map for every element
        for ni in range(n):
            for co in range(c_out):
                for ho in range(h_out):
                    for wo in range(w_out):
                        hi, bh = divmod(ho, bs)
                        wi, bw = divmod(wo, bs)
                        if mode == "DCR":
                            ci = (bh * bs + bw) * c_out + co
                            rule_desc = f"DCR: c_in = (bh×{bs}+bw)×{c_out} + c_out = ({bh}×{bs}+{bw})×{c_out}+{co} = {ci}"
                        else:
                            ci = co * (bs * bs) + (bh * bs + bw)
                            rule_desc = f"CRD: c_in = c_out×{bs}² + (bh×{bs}+bw) = {co}×{bs*bs}+({bh}×{bs}+{bw}) = {ci}"

                        in_coords = [ni, ci, hi, wi]
                        out_coords = [ni, co, ho, wo]
                        val = clean_scalar(y_arr[ni, co, ho, wo], y_td.dtype)
                        in_lin = compute_linear_index(in_coords, x_td.shape)
                        out_lin = compute_linear_index(out_coords, y_td.shape)

                        out_k = trace_key("Y", out_coords)
                        in_k = trace_key("X", in_coords)
                        trace_entries[out_k] = TraceEntry(
                            key=out_k,
                            tensor_id="Y",
                            coords=out_coords,
                            linear_index=out_lin,
                            value=val,
                            sources=[TraceRef(tensor_id="X", coords=in_coords, linear_index=in_lin, value=val, role="input", note_zh=rule_desc)],
                            targets=[],
                            formula_zh=f"Y[{ni},{co},{ho},{wo}] ← X[{ni},{ci},{hi},{wi}] = {val} ({rule_desc})",
                        )
                        trace_entries[in_k] = TraceEntry(
                            key=in_k,
                            tensor_id="X",
                            coords=in_coords,
                            linear_index=in_lin,
                            value=val,
                            sources=[],
                            targets=[TraceRef(tensor_id="Y", coords=out_coords, linear_index=out_lin, value=val, role="output", note_zh=rule_desc)],
                            formula_zh=f"X[{ni},{ci},{hi},{wi}] → Y[{ni},{co},{ho},{wo}] = {val} ({rule_desc})",
                        )

        # Generate step-by-step animation: each step maps one input spatial coord (ni, hi, wi) and output channel co
        # so that all bs*bs channels at that spatial location move together into a bs×bs spatial block!
        steps: list[AnimationStep] = []
        total_est = n * c_out * h_in * w_in
        truncated = False
        trunc_note = ""

        step_idx = 0
        for ni in range(n):
            for hi in range(h_in):
                for wi in range(w_in):
                    for co in range(c_out):
                        if len(steps) >= MAX_ANIMATION_STEPS:
                            truncated = True
                            trunc_note = f"步骤总数 {total_est} 超过上限 {MAX_ANIMATION_STEPS}，已截取前 {MAX_ANIMATION_STEPS} 步用于交互演示，完整数值结果与双向追踪已全量计算。"
                            break

                        highlights: list[StepHighlight] = []
                        writes: list[StepWrite] = []
                        transfers: list[StepTransfer] = []
                        src_vals: list[str] = []

                        slot = 0
                        for bh in range(bs):
                            for bw in range(bs):
                                if mode == "DCR":
                                    ci = (bh * bs + bw) * c_out + co
                                else:
                                    ci = co * (bs * bs) + (bh * bs + bw)
                                ho = hi * bs + bh
                                wo = wi * bs + bw
                                in_coords = [ni, ci, hi, wi]
                                out_coords = [ni, co, ho, wo]
                                val = clean_scalar(x_arr[ni, ci, hi, wi], x_td.dtype)
                                gid = f"g{slot % 4}"
                                badge = f"#{slot + 1}"
                                src_vals.append(f"C{ci}={val}")

                                highlights.append(
                                    StepHighlight(
                                        tensor_id="X",
                                        coords=in_coords,
                                        linear_index=compute_linear_index(in_coords, x_td.shape),
                                        role="input",
                                        group_id=gid,
                                        label=badge,
                                        value=val,
                                    )
                                )
                                highlights.append(
                                    StepHighlight(
                                        tensor_id="Y",
                                        coords=out_coords,
                                        linear_index=compute_linear_index(out_coords, y_td.shape),
                                        role="output",
                                        group_id=gid,
                                        label=badge,
                                        value=val,
                                    )
                                )
                                writes.append(
                                    StepWrite(
                                        tensor_id="Y",
                                        coords=out_coords,
                                        linear_index=compute_linear_index(out_coords, y_td.shape),
                                        value=val,
                                        mode="set",
                                        group_id=gid,
                                        label=badge,
                                    )
                                )
                                transfers.append(
                                    StepTransfer(
                                        from_tensor="X",
                                        from_coords=in_coords,
                                        to_tensor="Y",
                                        to_coords=out_coords,
                                        group_id=gid,
                                        label=badge,
                                        value=val,
                                    )
                                )
                                slot += 1

                        ho0, wo0 = hi * bs, wi * bs
                        mode_formula = (
                            rf"c_{{in}} = (b_h \cdot {bs} + b_w)\cdot {c_out} + {co}"
                            if mode == "DCR"
                            else rf"c_{{in}} = {co}\cdot {bs*bs} + (b_h \cdot {bs} + b_w)"
                        )
                        steps.append(
                            AnimationStep(
                                index=step_idx,
                                title_zh=f"搬运输入坐标 ({hi}, {wi}) 到输出通道 C{co} 的 {bs}×{bs} 方块",
                                description_zh=(
                                    f"模式 {mode}：从输入空间位置 ({hi},{wi}) 取出 {bs*bs} 个通道值（{', '.join(src_vals)}），"
                                    f"按左上→右上→左下→右下依次填入输出通道 C{co} 的区域 [{ho0}:{ho0+bs}, {wo0}:{wo0+bs}]。"
                                ),
                                formula_latex=rf"Y[{ni},{co},{hi}\cdot {bs}+b_h,{wi}\cdot {bs}+b_w] = X[{ni},c_{{in}},{hi},{wi}],\quad {mode_formula}",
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
        mode = str(attrs.get("mode", "DCR")).upper()
        n, c, h, w = x_td.shape
        c_out = c // (bs * bs)
        return ExplainPayload(
            principle_zh=(
                "DepthToSpace（像素重排 / PixelShuffle）把深度通道维度的数据按固定块大小 blocksize 折叠进空间高宽维度。"
                "在超分辨率、轻量级语义分割和深度估计解码器中，它常与前面的 1×1 或 3×3 卷积配合，代替转置卷积进行无棋盘效应上采样。\n"
                "• DCR 模式（ONNX 默认）：先按块内位置 (bh, bw) 分组，再按输出通道 c_out 排列，即输入通道展开为 [blocksize, blocksize, C_out]。\n"
                "• CRD 模式（与 PyTorch PixelShuffle 一致）：先按输出通道 c_out 分组，再按块内位置排列，即输入通道展开为 [C_out, blocksize, blocksize]。"
            ),
            formulas_latex=[
                r"Y[n, c_{out}, h \cdot b + b_h, w \cdot b + b_w] = X[n, c_{in}, h, w]",
                r"\text{DCR: } c_{in} = (b_h \cdot b + b_w)\cdot C_{out} + c_{out},\quad \text{CRD: } c_{in} = c_{out}\cdot b^2 + (b_h \cdot b + b_w)",
            ],
            shape_derivation_zh=f"X [{n}, {c}, {h}, {w}] --(blocksize={bs}, mode={mode})--> Y [{n}, {c_out}, {h*bs}, {w*bs}]",
            dtype_rules_zh=f"输入输出 dtype 严格一致（当前为 {x_td.dtype}），不做数值运算和舍入。",
            param_stats=ParamStats(
                input_elements=x_td.size,
                output_elements=y_td.size,
                trainable_params=0,
                estimated_macs=0,
                notes_zh="纯张量数据重排算子，参数量为 0，理论乘加计算量 MACs = 0（主要开销在内存搬运/排布转换）。",
            ),
            code_numpy=(
                f"import numpy as np\n"
                f"def depth_to_space(x, blocksize={bs}, mode='{mode}'):\n"
                f"    n, c, h, w = x.shape\n"
                f"    c_out = c // (blocksize * blocksize)\n"
                f"    if mode == 'DCR':\n"
                f"        x = x.reshape(n, blocksize, blocksize, c_out, h, w)\n"
                f"        x = x.transpose(0, 3, 4, 1, 5, 2)\n"
                f"    else:  # CRD\n"
                f"        x = x.reshape(n, c_out, blocksize, blocksize, h, w)\n"
                f"        x = x.transpose(0, 1, 4, 2, 5, 3)\n"
                f"    return x.reshape(n, c_out, h * blocksize, w * blocksize)"
            ),
            code_pytorch=(
                f"import torch\n"
                f"# 注意：PyTorch nn.PixelShuffle 仅对应 ONNX 的 CRD 模式\n"
                f"ps = torch.nn.PixelShuffle(upscale_factor={bs})\n"
                f"y_crd = ps(x)"
            ),
            code_cpp=(
                f"// NCHW 索引映射核心循环（{mode}, blocksize={bs}）\n"
                f"for (int n = 0; n < N; ++n)\n"
                f"  for (int co = 0; co < C_out; ++co)\n"
                f"    for (int ho = 0; ho < H * bs; ++ho)\n"
                f"      for (int wo = 0; wo < W * bs; ++wo) {{\n"
                f"        int hi = ho / bs, bh = ho % bs;\n"
                f"        int wi = wo / bs, bw = wo % bs;\n"
                f"        int ci = {'(bh * bs + bw) * C_out + co' if mode == 'DCR' else 'co * bs * bs + (bh * bs + bw)'};\n"
                f"        Y[n][co][ho][wo] = X[n][ci][hi][wi];\n"
                f"      }}"
            ),
            onnx_doc_url="https://onnx.ai/onnx/operators/onnx__DepthToSpace.html",
            deployment_notes_zh=(
                "端侧部署提示（RK3588 / RK1820）：\n"
                "1. 在 RKNN 中若前接 Conv 后接 DepthToSpace，注意 PyTorch 导出的 PixelShuffle 默认为 CRD，而部分框架或旧 Opset 导出为 DCR；若错误混用会导致 2×2 块内像素交错棋盘格异常。\n"
                "2. NPU 上 DepthToSpace 可能触发 NC1HWC2 打包重排工作区膨胀，当通道数不为 C2 对齐倍数时，可评估用等价 1×1 Conv 重排权重或 2×2 ConvTranspose 替代对比耗时。"
            ),
        )

    def adapt_from_node(self, node_detail: NodeDetailDTO) -> TeachingAdaptationDTO:
        attrs: dict[str, Any] = {"blocksize": 2, "mode": "DCR"}
        for a in node_detail.attributes:
            if a.name in ("blocksize", "mode") and a.value is not None:
                attrs[a.name] = a.value

        bs = int(attrs.get("blocksize", 2))
        mode = str(attrs.get("mode", "DCR")).upper()
        orig_in = node_detail.inputs[0].shape if node_detail.inputs else []
        substitutions: list[TeachingSubstitution] = []
        downscaled = False

        # Use small valid spatial size and up to 2 output channels for clarity
        c_in_orig = orig_in[1] if len(orig_in) == 4 and isinstance(orig_in[1], int) else bs * bs
        c_out_orig = max(1, c_in_orig // (bs * bs)) if c_in_orig >= bs * bs else 1
        c_out_teach = 2 if c_out_orig >= 2 else 1
        c_in_teach = c_out_teach * (bs * bs)
        h_teach, w_teach = (2, 2) if bs <= 3 else (1, 1)

        if len(orig_in) == 4 and orig_in != [1, c_in_teach, h_teach, w_teach]:
            downscaled = True
            substitutions.append(
                TeachingSubstitution(
                    item="输入张量 X 形状",
                    original=str(orig_in),
                    adapted=str([1, c_in_teach, h_teach, w_teach]),
                    reason_zh=f"保留 blocksize={bs} 与 mode={mode} 的通道→空间重排规则，将空间与输出通道缩至最小清晰演示规模。",
                )
            )
        substitutions.append(
            TeachingSubstitution(
                item="输入数值",
                original="模型运行期特征图",
                adapted=f"1 ~ {c_in_teach * h_teach * w_teach} 连续整数",
                reason_zh="静态结构阶段无真实激活值，使用唯一递增编号方便逐格反向溯源。",
            )
        )

        arr = np.arange(1, c_in_teach * h_teach * w_teach + 1, dtype=np.float32).reshape(1, c_in_teach, h_teach, w_teach)
        td = ndarray_to_tensor_data("X", arr, "FLOAT", "input", "缩小教学输入特征图")
        sim = self.simulate(inputs=[td], attrs={"blocksize": bs, "mode": mode}, opset=node_detail.opset)
        return TeachingAdaptationDTO(
            can_teach=True,
            can_preserve_semantics=True,
            reason_zh=f"已将真实 DepthToSpace（blocksize={bs}, mode={mode}）缩为可视教学实例。",
            downscaled=downscaled,
            substitutions=substitutions,
            simulation=sim,
        )
