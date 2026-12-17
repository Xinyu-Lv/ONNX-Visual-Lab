"""Template 13: Normalization operators (BatchNorm, LayerNorm, InstanceNorm, GroupNorm, RMSNorm, LpNorm, LRN, MVN)."""

from __future__ import annotations

from typing import Any
import numpy as np

from ...core.registry import register_operator_instance
from ...core.tensor_utils import (
    MAX_ANIMATION_STEPS,
    clean_scalar,
    compute_linear_index,
    coords_from_linear,
    ndarray_to_tensor_data,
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


class NormalizationOperator(BaseOperator):
    def __init__(self, op_type: str, zh_name: str, aliases: list[str], summary_zh: str, default_opset: int = 18, attr_schemas: list[AttrSchema] | None = None):
        self.op_type = op_type
        self.zh_name = zh_name
        self.aliases = aliases
        self.summary_zh = summary_zh
        self.default_opset = default_opset
        self.attr_schemas = attr_schemas or []

    def metadata(self) -> OperatorMetadata:
        cats = ["归一化", "Transformer 相关"] if self.op_type in ("LayerNormalization", "RMSNormalization") else ["归一化"]
        return OperatorMetadata(
            op_type=self.op_type,
            zh_name=self.zh_name,
            aliases=self.aliases,
            categories=cats,
            summary_zh=self.summary_zh,
            support_status="demo",
            default_opset=self.default_opset,
            min_opset=1,
            attr_schemas=self.attr_schemas,
            presets=[PresetInfo(id="default", name_zh="标准分阶段归一化示例", description_zh=self.summary_zh)],
            supports_bias=False,
            view_hints={"primary_view": "normalization_stages", "supports_bidirectional_trace": True},
        )

    def default_inputs(self, preset_id: str | None = None) -> tuple[list[TensorData], dict[str, Any], int]:
        op = self.op_type
        if op == "BatchNormalization":
            x = np.array([[[[1.0, 3.0], [5.0, 7.0]], [[2.0, 4.0], [6.0, 8.0]]]], dtype=np.float32)
            return [
                ndarray_to_tensor_data("X", x, "FLOAT", "input"),
                ndarray_to_tensor_data("scale", np.array([2.0, 0.5], dtype=np.float32), "FLOAT", "weight"),
                ndarray_to_tensor_data("B", np.array([1.0, -1.0], dtype=np.float32), "FLOAT", "bias"),
                ndarray_to_tensor_data("input_mean", np.array([4.0, 5.0], dtype=np.float32), "FLOAT", "weight"),
                ndarray_to_tensor_data("input_var", np.array([5.0, 5.0], dtype=np.float32), "FLOAT", "weight"),
            ], {"epsilon": 1e-5}, 15
        if op == "LayerNormalization":
            x = np.array([[1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0]], dtype=np.float32)
            return [
                ndarray_to_tensor_data("X", x, "FLOAT", "input"),
                ndarray_to_tensor_data("Scale", np.array([1.0, 1.0, 2.0, 0.5], dtype=np.float32), "FLOAT", "weight"),
                ndarray_to_tensor_data("B", np.array([0.0, 1.0, 0.0, -1.0], dtype=np.float32), "FLOAT", "bias"),
            ], {"axis": -1, "epsilon": 1e-5}, 17
        if op == "RMSNormalization":
            x = np.array([[1.0, 2.0, 3.0, 4.0], [0.0, 3.0, 4.0, 0.0]], dtype=np.float32)
            return [
                ndarray_to_tensor_data("X", x, "FLOAT", "input"),
                ndarray_to_tensor_data("scale", np.array([1.0, 1.0, 2.0, 0.5], dtype=np.float32), "FLOAT", "weight"),
            ], {"axis": -1, "epsilon": 1e-5}, 23
        if op == "InstanceNormalization":
            x = np.array([[[[1.0, 2.0], [3.0, 4.0]], [[10.0, 20.0], [30.0, 40.0]]]], dtype=np.float32)
            return [
                ndarray_to_tensor_data("input", x, "FLOAT", "input"),
                ndarray_to_tensor_data("scale", np.array([1.0, 0.5], dtype=np.float32), "FLOAT", "weight"),
                ndarray_to_tensor_data("B", np.array([0.0, 1.0], dtype=np.float32), "FLOAT", "bias"),
            ], {"epsilon": 1e-5}, 6
        if op == "GroupNormalization":
            x = np.arange(1, 17, dtype=np.float32).reshape(1, 4, 2, 2)
            return [
                ndarray_to_tensor_data("X", x, "FLOAT", "input"),
                ndarray_to_tensor_data("scale", np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32), "FLOAT", "weight"),
                ndarray_to_tensor_data("bias", np.array([0.0, 0.0, 1.0, -1.0], dtype=np.float32), "FLOAT", "bias"),
            ], {"num_groups": 2, "epsilon": 1e-5}, 21
        if op == "LpNormalization":
            x = np.array([[3.0, 4.0], [1.0, 1.0]], dtype=np.float32)
            return [ndarray_to_tensor_data("input", x, "FLOAT", "input")], {"axis": -1, "p": 2}, 1
        if op == "LRN":
            x = np.array([[[[1.0]], [[2.0]], [[3.0]], [[4.0]]]], dtype=np.float32)
            return [ndarray_to_tensor_data("X", x, "FLOAT", "input")], {"size": 3, "alpha": 0.0001, "beta": 0.75, "bias": 1.0}, 13
        if op == "MeanVarianceNormalization":
            x = np.array([[[[1.0, 2.0], [3.0, 4.0]], [[2.0, 4.0], [6.0, 8.0]]]], dtype=np.float32)
            return [ndarray_to_tensor_data("X", x, "FLOAT", "input")], {"axes": [0, 2, 3]}, 13
        return [], {}, self.default_opset

    def validate(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ValidationResult:
        op = self.op_type
        if op == "GroupNormalization" and len(inputs[0].shape) >= 2:
            c = inputs[0].shape[1]
            ng = int(attrs.get("num_groups", 2))
            if ng < 1 or c % ng != 0:
                return ValidationResult(valid=False, errors=[FieldError(field="attrs.num_groups", message_zh=f"通道数 C={c} 必须能被 num_groups={ng} 整除。")])
        return ValidationResult(valid=True)

    def _run_norm(self, inputs: list[TensorData], attrs: dict[str, Any]):
        op = self.op_type
        x = tensor_data_to_ndarray(inputs[0]).astype(np.float64)
        eps = float(attrs.get("epsilon", 1e-5))
        group_stats: list[dict[str, Any]] = []

        if op == "BatchNormalization":
            sc = tensor_data_to_ndarray(inputs[1]).astype(np.float64).reshape(1, -1, 1, 1)
            b = tensor_data_to_ndarray(inputs[2]).astype(np.float64).reshape(1, -1, 1, 1)
            mean = tensor_data_to_ndarray(inputs[3]).astype(np.float64).reshape(1, -1, 1, 1)
            var = tensor_data_to_ndarray(inputs[4]).astype(np.float64).reshape(1, -1, 1, 1)
            norm = (x - mean) / np.sqrt(var + eps)
            y = norm * sc + b
            for ci in range(x.shape[1]):
                group_stats.append({"label": f"通道 C{ci}", "mean": round(float(mean[0, ci, 0, 0]), 4), "var": round(float(var[0, ci, 0, 0]), 4), "scale": round(float(sc[0, ci, 0, 0]), 4), "bias": round(float(b[0, ci, 0, 0]), 4)})
            return y, norm, group_stats

        if op in ("LayerNormalization", "RMSNormalization"):
            ax = int(attrs.get("axis", -1))
            if ax < 0:
                ax += x.ndim
            red_axes = tuple(range(ax, x.ndim))
            sc = tensor_data_to_ndarray(inputs[1]).astype(np.float64)
            b = tensor_data_to_ndarray(inputs[2]).astype(np.float64) if (op == "LayerNormalization" and len(inputs) >= 3 and inputs[2] is not None) else 0.0
            if op == "LayerNormalization":
                mean = np.mean(x, axis=red_axes, keepdims=True)
                var = np.var(x, axis=red_axes, keepdims=True)
                norm = (x - mean) / np.sqrt(var + eps)
                for idx in np.ndindex(*x.shape[:ax]):
                    group_stats.append({"label": f"样本 {list(idx)}", "mean": round(float(mean[idx].flat[0]), 4), "var": round(float(var[idx].flat[0]), 4)})
            else:
                ms = np.mean(x ** 2, axis=red_axes, keepdims=True)
                rms = np.sqrt(ms + eps)
                norm = x / rms
                for idx in np.ndindex(*x.shape[:ax]):
                    group_stats.append({"label": f"样本 {list(idx)}", "rms": round(float(rms[idx].flat[0]), 4)})
            y = norm * sc + b
            return y, norm, group_stats

        if op == "InstanceNormalization":
            sc = tensor_data_to_ndarray(inputs[1]).astype(np.float64).reshape(1, -1, 1, 1)
            b = tensor_data_to_ndarray(inputs[2]).astype(np.float64).reshape(1, -1, 1, 1)
            red = tuple(range(2, x.ndim))
            mean = np.mean(x, axis=red, keepdims=True)
            var = np.var(x, axis=red, keepdims=True)
            norm = (x - mean) / np.sqrt(var + eps)
            y = norm * sc + b
            for ci in range(x.shape[1]):
                group_stats.append({"label": f"N0·C{ci}", "mean": round(float(mean[0, ci, 0, 0]), 4), "var": round(float(var[0, ci, 0, 0]), 4)})
            return y, norm, group_stats

        if op == "GroupNormalization":
            ng = int(attrs.get("num_groups", 2))
            n, c = x.shape[0], x.shape[1]
            xg = x.reshape(n, ng, c // ng, *x.shape[2:])
            red = tuple(range(2, xg.ndim))
            mean = np.mean(xg, axis=red, keepdims=True)
            var = np.var(xg, axis=red, keepdims=True)
            norm = ((xg - mean) / np.sqrt(var + eps)).reshape(x.shape)
            sc = tensor_data_to_ndarray(inputs[1]).astype(np.float64).reshape(1, c, *([1] * (x.ndim - 2)))
            b = tensor_data_to_ndarray(inputs[2]).astype(np.float64).reshape(1, c, *([1] * (x.ndim - 2)))
            y = norm * sc + b
            for gi in range(ng):
                group_stats.append({"label": f"组 G{gi}", "mean": round(float(mean[0, gi].flat[0]), 4), "var": round(float(var[0, gi].flat[0]), 4)})
            return y, norm, group_stats

        if op == "LpNormalization":
            ax = int(attrs.get("axis", -1))
            p = int(attrs.get("p", 2))
            norm_val = np.sum(np.abs(x) ** p, axis=ax, keepdims=True) ** (1.0 / p)
            y = x / np.maximum(norm_val, 1e-12)
            for idx in range(x.shape[0]):
                group_stats.append({"label": f"向量 {idx}", f"L{p}模长": round(float(norm_val[idx].flat[0]), 4)})
            return y, y, group_stats

        if op == "LRN":
            size = int(attrs.get("size", 3))
            alpha = float(attrs.get("alpha", 0.0001))
            beta = float(attrs.get("beta", 0.75))
            bias = float(attrs.get("bias", 1.0))
            c = x.shape[1]
            half = size // 2
            sq = x ** 2
            denom = np.zeros_like(x)
            for ci in range(c):
                lo, hi = max(0, ci - half), min(c, ci + half + 1)
                denom[:, ci] = (bias + (alpha / size) * np.sum(sq[:, lo:hi], axis=1)) ** beta
            y = x / denom
            group_stats.append({"label": "跨通道窗口", "size": size, "alpha": alpha, "beta": beta, "bias": bias})
            return y, denom, group_stats

        if op == "MeanVarianceNormalization":
            axes = tuple(int(a) for a in attrs.get("axes", [0, 2, 3]))
            mean = np.mean(x, axis=axes, keepdims=True)
            std = np.std(x, axis=axes, keepdims=True)
            y = (x - mean) / np.maximum(std, 1e-9)
            group_stats.append({"label": f"axes={list(axes)}", "mean": round(float(mean.flat[0]), 4), "std": round(float(std.flat[0]), 4)})
            return y, y, group_stats

        return x, x, []

    def infer_shape(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> dict[str, Any]:
        s = inputs[0].shape
        return {"output_shapes": [s], "derivation_zh": f"{self.op_type} 保持输出形状 {s} 不变。"}

    def compute(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> list[TensorData]:
        y, _, _ = self._run_norm(inputs, attrs)
        return [ndarray_to_tensor_data("Y", y, inputs[0].dtype, "output")]

    def generate_steps(self, inputs: list[TensorData], outputs: list[TensorData], attrs: dict[str, Any], opset: int):
        x_td, y_td = inputs[0], outputs[0]
        x_arr = tensor_data_to_ndarray(x_td)
        y_arr, norm_arr, group_stats = self._run_norm(inputs, attrs)
        norm_td = ndarray_to_tensor_data("Normalized", norm_arr, x_td.dtype, "intermediate", "中间标准化张量 x̂ = (x - μ)/σ")

        steps: list[AnimationStep] = []
        trace_entries: dict[str, TraceEntry] = {}

        # Stage 0: Show computed statistics & normalized intermediate tensor
        hl_stat = [StepHighlight(tensor_id=x_td.name, coords=coords_from_linear(i, x_td.shape), linear_index=i, role="input", group_id="g0", label="统计", value=x_td.flat[i]) for i in range(min(x_td.size, 16))]
        wr_norm = [StepWrite(tensor_id="Normalized", coords=coords_from_linear(i, x_td.shape), linear_index=i, value=clean_scalar(norm_arr.flat[i], x_td.dtype), mode="set", group_id="g1", label="x̂") for i in range(norm_arr.size)]
        steps.append(
            AnimationStep(
                index=0,
                title_zh=f"阶段一：统计均值/方差并标准化 → Normalized",
                description_zh=f"按 {self.zh_name} 规则统计各组/通道的统计量，并计算零均值单位方差的中间张量 x̂。",
                formula_latex=r"\hat{x} = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}}",
                highlights=hl_stat,
                writes=wr_norm,
                extra={"norm_stats": group_stats},
            )
        )

        # Stage 1+: Affine scale/bias & write each output element
        for lin in range(min(y_td.size, MAX_ANIMATION_STEPS - 1)):
            oc = coords_from_linear(lin, y_td.shape)
            xv = clean_scalar(x_arr[tuple(oc)], x_td.dtype)
            nv = clean_scalar(norm_arr[tuple(oc)], x_td.dtype)
            yv = clean_scalar(y_arr[tuple(oc)], y_td.dtype)
            hl = [
                StepHighlight(tensor_id=x_td.name, coords=oc, linear_index=lin, role="input", group_id=f"g{lin%4}", label="x", value=xv),
                StepHighlight(tensor_id="Normalized", coords=oc, linear_index=lin, role="intermediate", group_id=f"g{lin%4}", label="x̂", value=nv),
                StepHighlight(tensor_id="Y", coords=oc, linear_index=lin, role="output", group_id=f"g{lin%4}", label="y", value=yv),
            ]
            trace_entries[trace_key("Y", oc)] = TraceEntry(
                key=trace_key("Y", oc), tensor_id="Y", coords=oc, linear_index=lin, value=yv,
                sources=[TraceRef(tensor_id=x_td.name, coords=oc, linear_index=lin, value=xv, role="input"), TraceRef(tensor_id="Normalized", coords=oc, linear_index=lin, value=nv, role="intermediate")],
                formula_zh=f"Y{oc}: 标准化 {nv} 经仿射变换得到 {yv}",
            )
            steps.append(
                AnimationStep(
                    index=len(steps),
                    title_zh=f"阶段二：仿射变换写入 Y{oc} = {yv}",
                    description_zh=f"将标准化值 x̂{oc}={nv} 乘以 scale 并加 bias，写入输出 Y{oc}={yv}。",
                    formula_latex=rf"Y{oc} = \gamma \cdot ({nv}) + \beta = {yv}",
                    highlights=hl,
                    writes=[StepWrite(tensor_id="Y", coords=oc, linear_index=lin, value=yv, mode="set", group_id=f"g{lin%4}", label="y")],
                    extra={"norm_stats": group_stats},
                )
            )

        return steps, TraceMap(entries=trace_entries), False, "", {
            "total_steps_estimated": len(steps),
            "intermediate_tensors": [norm_td.model_dump()],
        }

    def explain(self, inputs: list[TensorData], outputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ExplainPayload:
        return ExplainPayload(
            principle_zh=f"{self.zh_name}（{self.op_type}）：{self.summary_zh}",
            formulas_latex=[r"Y = \gamma \cdot \frac{X - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta"],
            shape_derivation_zh=f"{inputs[0].shape} → {outputs[0].shape}",
            dtype_rules_zh=f"输出类型：{outputs[0].dtype}",
            param_stats=ParamStats(input_elements=inputs[0].size, output_elements=outputs[0].size, estimated_macs=outputs[0].size * 3),
            code_numpy=f"# {self.op_type} normalization",
            code_pytorch=f"# torch.nn.{self.op_type}",
            code_cpp=f"// {self.op_type}",
            onnx_doc_url=f"https://onnx.ai/onnx/operators/onnx__{self.op_type}.html",
            deployment_notes_zh="RK3588 / RK1820 提示：推理时 BatchNormalization 常被折叠进前级 Conv 的权重与偏置；LayerNormalization / RMSNormalization 需保持较高精度（FP16）避免方差归约误差放大。GroupNormalization 注意 Opset 18 (scale=[G]) 与 Opset 21 (scale=[C]) 的差异。",
        )


for _n_spec in [
    ("BatchNormalization", "批归一化", ["bn", "batchnorm", "批标准化"], "推理阶段使用统计好的 running_mean 与 running_var 按通道标准化并做仿射变换。", 15, [AttrSchema(name="epsilon", type="float", default=1e-5, description_zh="防止除零的平滑常量 ε。")]),
    ("LayerNormalization", "层归一化", ["ln", "layernorm", "层标准化"], "沿最后若干维对每个样本独立计算均值和方差进行归一化（Transformer 标配）。", 17, [AttrSchema(name="axis", type="int", default=-1, description_zh="开始归一化的轴。"), AttrSchema(name="epsilon", type="float", default=1e-5, description_zh="平滑常量 ε。")]),
    ("InstanceNormalization", "实例归一化", ["instancenorm", "in"], "对每个样本的每个通道独立在空间维 (H, W) 上归一化（风格迁移常用）。", 6, [AttrSchema(name="epsilon", type="float", default=1e-5, description_zh="平滑常量 ε。")]),
    ("GroupNormalization", "分组归一化", ["groupnorm", "gn"], "将 C 个通道分为 num_groups 组并在组内做空间+通道归一化（Opset 21 scale/bias 形状为 [C]）。", 21, [AttrSchema(name="num_groups", type="int", default=2, min_value=1, description_zh="通道分组数。"), AttrSchema(name="epsilon", type="float", default=1e-5, description_zh="平滑常量 ε。")]),
    ("RMSNormalization", "均方根归一化", ["rmsnorm", "均方根归一化"], "省去减均值步骤，直接除以均方根 RMS(x) 并乘以 scale（LLaMA/Qwen 大模型标配）。", 23, [AttrSchema(name="axis", type="int", default=-1, description_zh="归一化起始轴。"), AttrSchema(name="epsilon", type="float", default=1e-5, description_zh="平滑常量 ε。")]),
    ("LpNormalization", "Lp 向量归一化", ["lpnorm", "l2norm", "单位化"], "沿 axis 将向量除以其 Lp 范数，使每条向量模长为 1。", 1, [AttrSchema(name="axis", type="int", default=-1, description_zh="归一化轴。"), AttrSchema(name="p", type="int", default=2, options=[1, 2], description_zh="范数阶数 p=1 或 2。")]),
    ("LRN", "局部响应归一化", ["lrn"], "在邻近 size 个通道的平方和上做局部能量抑制。", 13, [AttrSchema(name="size", type="int", default=3, min_value=1, description_zh="邻域通道数。"), AttrSchema(name="alpha", type="float", default=0.0001, description_zh="缩放系数。"), AttrSchema(name="beta", type="float", default=0.75, description_zh="幂指数。"), AttrSchema(name="bias", type="float", default=1.0, description_zh="偏移量。")]),
    ("MeanVarianceNormalization", "均值方差归一化", ["mvn"], "沿 axes 对特征做零均值单位方差标准化（无仿射参数）。", 13, [AttrSchema(name="axes", type="ints", default=[0, 2, 3], description_zh="统计归约轴。")]),
]:
    register_operator_instance(NormalizationOperator(*_n_spec))
