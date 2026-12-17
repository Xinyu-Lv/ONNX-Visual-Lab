"""Template 1 & 10: Reusable unary elementwise & activation/math curve animation engine."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable
import numpy as np

from ...core.registry import register_operator_instance
from ...core.tensor_utils import (
    MAX_ANIMATION_STEPS,
    clean_scalar,
    coords_from_linear,
    is_float_dtype,
    is_int_dtype,
    ndarray_to_tensor_data,
    tensor_data_to_ndarray,
    trace_key,
)
from ...core.types import (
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
from ..base import BaseOperator


def _erf_vec(x: np.ndarray) -> np.ndarray:
    return np.vectorize(math.erf, otypes=[np.float64])(x.astype(np.float64))


@dataclass
class UnaryOpConfig:
    op_type: str
    zh_name: str
    aliases: list[str]
    categories: list[str]
    summary_zh: str
    principle_zh: str
    formula_latex: str
    step_latex_fn: Callable[[Any, dict[str, Any], Any], str]
    compute_fn: Callable[[np.ndarray, dict[str, Any]], np.ndarray]
    default_values: list[list[float | int | bool]]
    default_dtype: str = "FLOAT"
    allowed_dtypes: str = "float"  # "float" | "numeric" | "int" | "bool" | "any"
    out_dtype_override: str | None = None
    default_opset: int = 18
    min_opset: int = 1
    attr_schemas: list[AttrSchema] = field(default_factory=list)
    default_attrs: dict[str, Any] = field(default_factory=dict)
    enable_curve: bool = False
    curve_domain: tuple[float, float] = (-4.0, 4.0)
    domain_check_fn: Callable[[np.ndarray, dict[str, Any]], str | None] | None = None
    code_numpy: str = ""
    code_pytorch: str = ""
    code_cpp: str = ""
    deployment_notes_zh: str = ""


class UnaryElementwiseOperator(BaseOperator):
    def __init__(self, cfg: UnaryOpConfig):
        self.cfg = cfg

    def metadata(self) -> OperatorMetadata:
        return OperatorMetadata(
            op_type=self.cfg.op_type,
            zh_name=self.cfg.zh_name,
            aliases=self.cfg.aliases,
            categories=self.cfg.categories,
            summary_zh=self.cfg.summary_zh,
            support_status="demo",
            default_opset=self.cfg.default_opset,
            min_opset=self.cfg.min_opset,
            attr_schemas=self.cfg.attr_schemas,
            presets=[
                PresetInfo(
                    id="default",
                    name_zh=f"标准教学示例 {len(self.cfg.default_values)}×{len(self.cfg.default_values[0])}",
                    description_zh=self.cfg.summary_zh,
                )
            ],
            supports_bias=False,
            view_hints={
                "primary_view": "unary_curve" if self.cfg.enable_curve else "unary_elementwise",
                "supports_bidirectional_trace": True,
            },
        )

    def default_inputs(self, preset_id: str | None = None) -> tuple[list[TensorData], dict[str, Any], int]:
        from ...core.tensor_utils import np_dtype_of
        arr = np.array(self.cfg.default_values, dtype=np_dtype_of(self.cfg.default_dtype))
        return (
            [ndarray_to_tensor_data("X", arr, self.cfg.default_dtype, "input", f"输入张量 X ({self.cfg.default_dtype})")],
            dict(self.cfg.default_attrs),
            self.cfg.default_opset,
        )

    def validate(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ValidationResult:
        errors: list[FieldError] = []
        if not inputs:
            return ValidationResult(valid=False, errors=[FieldError(field="inputs.X", message_zh="缺少输入张量 X。")])
        x = inputs[0]
        if self.cfg.allowed_dtypes == "float" and not is_float_dtype(x.dtype):
            errors.append(
                FieldError(
                    field="inputs.X.dtype",
                    message_zh=f"{self.cfg.op_type} 要求浮点输入（FLOAT / FLOAT16 / DOUBLE），当前为 {x.dtype}。",
                    suggestion_zh="请将输入 dtype 改为 FLOAT。",
                )
            )
        elif self.cfg.allowed_dtypes == "int" and not is_int_dtype(x.dtype):
            errors.append(
                FieldError(
                    field="inputs.X.dtype",
                    message_zh=f"{self.cfg.op_type} 要求整数输入（INT8 / UINT8 / INT16 / INT32 / INT64），当前为 {x.dtype}。",
                    suggestion_zh="请将输入 dtype 改为 INT32 或 INT8。",
                )
            )
        elif self.cfg.allowed_dtypes == "bool" and x.dtype != "BOOL":
            errors.append(
                FieldError(
                    field="inputs.X.dtype",
                    message_zh=f"{self.cfg.op_type} 要求布尔类型 BOOL 输入，当前为 {x.dtype}。",
                    suggestion_zh="请将 dtype 切换为 BOOL。",
                )
            )
        elif self.cfg.allowed_dtypes == "numeric" and x.dtype == "BOOL":
            errors.append(
                FieldError(
                    field="inputs.X.dtype",
                    message_zh=f"{self.cfg.op_type} 不支持 BOOL 输入，请改用数值类型。",
                )
            )

        if not errors and self.cfg.domain_check_fn is not None:
            arr = tensor_data_to_ndarray(x)
            dom_err = self.cfg.domain_check_fn(arr, attrs)
            if dom_err:
                errors.append(FieldError(field="inputs.X", message_zh=dom_err, suggestion_zh="请调整定义域越界的元素。"))

        return ValidationResult(valid=len(errors) == 0, errors=errors)

    def infer_shape(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> dict[str, Any]:
        s = inputs[0].shape
        return {"output_shapes": [s], "derivation_zh": f"逐元素算子保持形状不变：{s} → {s}。"}

    def compute(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> list[TensorData]:
        x_td = inputs[0]
        arr = tensor_data_to_ndarray(x_td)
        out_arr = self.cfg.compute_fn(arr, attrs)
        out_dt = self.cfg.out_dtype_override or x_td.dtype
        return [ndarray_to_tensor_data("Y", out_arr, out_dt, "output", f"{self.cfg.zh_name}输出")]

    def generate_steps(
        self,
        inputs: list[TensorData],
        outputs: list[TensorData],
        attrs: dict[str, Any],
        opset: int,
    ) -> tuple[list[AnimationStep], TraceMap, bool, str, dict[str, Any]]:
        in_td, out_td = inputs[0], outputs[0]
        total = in_td.size
        steps: list[AnimationStep] = []
        trace_entries: dict[str, TraceEntry] = {}
        truncated = False
        trunc_note = ""

        extra_meta: dict[str, Any] = {"total_steps_estimated": total}
        if self.cfg.enable_curve and is_float_dtype(in_td.dtype):
            xs_in = [float(v) for v in in_td.flat] if total > 0 else [0.0]
            lo, hi = self.cfg.curve_domain
            lo = max(lo, min(lo, min(xs_in) - 0.5))
            hi = min(hi, max(hi, max(xs_in) + 0.5))
            xs = np.linspace(lo, hi, 81, dtype=np.float32)
            try:
                ys = self.cfg.compute_fn(xs, attrs)
                samples = []
                for xv, yv in zip(xs.tolist(), ys.tolist()):
                    if math.isfinite(yv) and abs(yv) < 1e4:
                        samples.append({"x": round(float(xv), 4), "y": round(float(yv), 4)})
                extra_meta["curve_samples"] = samples
                extra_meta["curve_title"] = f"{self.cfg.op_type} ({self.cfg.zh_name}) 函数曲线"
            except Exception:
                pass

        for lin in range(total):
            c = coords_from_linear(lin, in_td.shape)
            xv = clean_scalar(in_td.flat[lin], in_td.dtype)
            yv = clean_scalar(out_td.flat[lin], out_td.dtype)
            in_k = trace_key("X", c)
            out_k = trace_key("Y", c)
            trace_entries[out_k] = TraceEntry(
                key=out_k, tensor_id="Y", coords=c, linear_index=lin, value=yv,
                sources=[TraceRef(tensor_id="X", coords=c, linear_index=lin, value=xv, role="input", note_zh=f"{self.cfg.op_type}({xv}) = {yv}")],
                formula_zh=f"Y{c} = {self.cfg.op_type}({xv}) = {yv}",
            )
            trace_entries[in_k] = TraceEntry(
                key=in_k, tensor_id="X", coords=c, linear_index=lin, value=xv,
                targets=[TraceRef(tensor_id="Y", coords=c, linear_index=lin, value=yv, role="output", note_zh=f"{self.cfg.op_type}({xv}) = {yv}")],
                formula_zh=f"X{c}={xv} → Y{c}={yv}",
            )

            if len(steps) < MAX_ANIMATION_STEPS:
                gid = f"g{lin % 4}"
                badge = f"#{lin + 1}"
                step_extra: dict[str, Any] = {}
                if self.cfg.enable_curve and isinstance(xv, (int, float)) and isinstance(yv, (int, float)) and math.isfinite(float(yv)):
                    step_extra["point"] = {"x": float(xv), "y": float(yv)}
                steps.append(
                    AnimationStep(
                        index=lin,
                        title_zh=f"坐标 {c}: {self.cfg.op_type}({xv}) → {yv}",
                        description_zh=f"读取 X{c}={xv}，按 {self.cfg.zh_name} 规则计算并写入 Y{c}={yv}。",
                        formula_latex=self.cfg.step_latex_fn(xv, attrs, yv),
                        highlights=[
                            StepHighlight(tensor_id="X", coords=c, linear_index=lin, role="input", group_id=gid, label=badge, value=xv),
                            StepHighlight(tensor_id="Y", coords=c, linear_index=lin, role="output", group_id=gid, label=badge, value=yv),
                        ],
                        writes=[StepWrite(tensor_id="Y", coords=c, linear_index=lin, value=yv, mode="set", group_id=gid, label=badge)],
                        extra=step_extra,
                    )
                )
            else:
                truncated = True

        if truncated:
            trunc_note = f"元素总数 {total} 超过 {MAX_ANIMATION_STEPS}，已截取前 {MAX_ANIMATION_STEPS} 步。"

        return steps, TraceMap(entries=trace_entries), truncated, trunc_note, extra_meta

    def explain(self, inputs: list[TensorData], outputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ExplainPayload:
        in_td, out_td = inputs[0], outputs[0]
        return ExplainPayload(
            principle_zh=self.cfg.principle_zh,
            formulas_latex=[self.cfg.formula_latex],
            shape_derivation_zh=f"逐元素运算保持形状不变：{in_td.shape} → {out_td.shape}",
            dtype_rules_zh=f"输入 {in_td.dtype} → 输出 {out_td.dtype}。",
            param_stats=ParamStats(input_elements=in_td.size, output_elements=out_td.size, trainable_params=0, estimated_macs=in_td.size),
            code_numpy=self.cfg.code_numpy or f"import numpy as np\n# {self.cfg.op_type}",
            code_pytorch=self.cfg.code_pytorch or f"import torch\n# {self.cfg.op_type}",
            code_cpp=self.cfg.code_cpp or f"// elementwise {self.cfg.op_type}",
            onnx_doc_url=f"https://onnx.ai/onnx/operators/onnx__{self.cfg.op_type}.html",
            deployment_notes_zh=self.cfg.deployment_notes_zh or "逐元素算子计算规则简单，端侧部署主要关注向量化带宽、数据排布对齐及量化前后动态范围。",
        )

    def adapt_from_node(self, node_detail: NodeDetailDTO) -> TeachingAdaptationDTO:
        attrs = dict(self.cfg.default_attrs)
        for a in node_detail.attributes:
            if a.name in attrs and a.value is not None:
                attrs[a.name] = a.value
        def_in, _, _ = self.default_inputs()
        sim = self.simulate(inputs=def_in, attrs=attrs, opset=node_detail.opset)
        orig = node_detail.inputs[0].shape if node_detail.inputs else []
        subs = [TeachingSubstitution(item="输入 X", original=str(orig), adapted=str(def_in[0].shape), reason_zh=f"保留 {self.cfg.op_type} 属性与逐元素语义，缩为标准教学小矩阵。")]
        return TeachingAdaptationDTO(can_teach=True, can_preserve_semantics=True, reason_zh=f"已适配 {self.cfg.op_type} 教学演示。", downscaled=True, substitutions=subs, simulation=sim)


# --- Domain checks ---
def _chk_non_neg(arr: np.ndarray, _: dict) -> str | None:
    if np.any(arr < 0):
        return "输入包含负数：实数域内 Sqrt 要求输入 X >= 0。"
    return None

def _chk_pos(arr: np.ndarray, _: dict) -> str | None:
    if np.any(arr <= 0):
        return "输入包含 <= 0 的元素：自然对数 Log 要求 X > 0。"
    return None

def _chk_nonzero(arr: np.ndarray, _: dict) -> str | None:
    if np.any(arr == 0):
        return "输入包含 0：倒数 Reciprocal 要求 X != 0（除以 0 会产生 Inf）。"
    return None

def _chk_unit_closed(arr: np.ndarray, _: dict) -> str | None:
    if np.any((arr < -1.0) | (arr > 1.0)):
        return "输入越界：反三角函数定义域要求 X 落在 [-1, 1] 区间内。"
    return None

def _chk_ge_one(arr: np.ndarray, _: dict) -> str | None:
    if np.any(arr < 1.0):
        return "输入越界：反双曲余弦 Acosh 定义域要求 X >= 1。"
    return None

def _chk_unit_open(arr: np.ndarray, _: dict) -> str | None:
    if np.any((arr <= -1.0) | (arr >= 1.0)):
        return "输入越界：反双曲正切 Atanh 定义域要求 -1 < X < 1。"
    return None


# --- Register 42 Unary / Activation / Curve Operators ---
_UNARY_CONFIGS: list[UnaryOpConfig] = [
    # 1. Basic Math (no curve or curve optional)
    UnaryOpConfig(
        op_type="Abs", zh_name="绝对值", aliases=["abs", "绝对值"], categories=["基础数学"],
        summary_zh="逐元素计算输入张量的绝对值 |x|。",
        principle_zh="对输入每个元素取绝对值：正数和零保持不变，负数变正数。",
        formula_latex=r"Y[i] = |X[i]|",
        step_latex_fn=lambda x, a, y: rf"|{x}| = {y}",
        compute_fn=lambda arr, a: np.abs(arr),
        default_values=[[-3.5, -1.0, 0.0], [1.2, -0.5, 4.0]],
        allowed_dtypes="numeric", enable_curve=True,
        code_numpy="y = np.abs(x)", code_pytorch="y = torch.abs(x)",
    ),
    UnaryOpConfig(
        op_type="Neg", zh_name="取反", aliases=["neg", "负号", "相反数"], categories=["基础数学"],
        summary_zh="逐元素计算输入张量的相反数 -x。",
        principle_zh="将每个输入元素乘以 -1，正负号翻转。",
        formula_latex=r"Y[i] = -X[i]",
        step_latex_fn=lambda x, a, y: rf"-({x}) = {y}",
        compute_fn=lambda arr, a: np.negative(arr),
        default_values=[[-3.0, 0.0, 1.5], [2.5, -4.0, 6.0]],
        allowed_dtypes="numeric", enable_curve=True,
        code_numpy="y = -x", code_pytorch="y = torch.neg(x)",
    ),
    UnaryOpConfig(
        op_type="Sign", zh_name="符号函数", aliases=["sign", "符号"], categories=["基础数学"],
        summary_zh="返回每个元素的符号：正数为 1，负数为 -1，零为 0。",
        principle_zh="常用于梯度方向提取或符号二值化。",
        formula_latex=r"Y[i] = \text{sign}(X[i]) \in \{-1, 0, 1\}",
        step_latex_fn=lambda x, a, y: rf"\text{{sign}}({x}) = {y}",
        compute_fn=lambda arr, a: np.sign(arr),
        default_values=[[-5.0, -0.1, 0.0], [0.0, 0.8, 12.0]],
        allowed_dtypes="numeric", enable_curve=True,
        code_numpy="y = np.sign(x)", code_pytorch="y = torch.sign(x)",
    ),
    UnaryOpConfig(
        op_type="Ceil", zh_name="向上取整", aliases=["ceil", "向上取整"], categories=["基础数学"],
        summary_zh="返回不小于输入元素的最小整数值。",
        principle_zh="沿数轴向正无穷方向取最近整数，例如 ceil(-1.2)=-1，ceil(1.2)=2。",
        formula_latex=r"Y[i] = \lceil X[i] \rceil",
        step_latex_fn=lambda x, a, y: rf"\lceil {x} \rceil = {y}",
        compute_fn=lambda arr, a: np.ceil(arr),
        default_values=[[-2.7, -1.0, -0.2], [0.1, 1.5, 2.9]],
        enable_curve=True,
        code_numpy="y = np.ceil(x)", code_pytorch="y = torch.ceil(x)",
    ),
    UnaryOpConfig(
        op_type="Floor", zh_name="向下取整", aliases=["floor", "向下取整"], categories=["基础数学"],
        summary_zh="返回不大于输入元素的最大整数值。",
        principle_zh="沿数轴向负无穷方向取最近整数，例如 floor(-1.2)=-2，floor(1.8)=1。常用于坐标网格索引计算。",
        formula_latex=r"Y[i] = \lfloor X[i] \rfloor",
        step_latex_fn=lambda x, a, y: rf"\lfloor {x} \rfloor = {y}",
        compute_fn=lambda arr, a: np.floor(arr),
        default_values=[[-2.7, -1.0, -0.2], [0.1, 1.5, 2.9]],
        enable_curve=True,
        code_numpy="y = np.floor(x)", code_pytorch="y = torch.floor(x)",
    ),
    UnaryOpConfig(
        op_type="Round", zh_name="四舍六入五成双", aliases=["round", "取整", "舍入"], categories=["基础数学"],
        summary_zh="按照 IEEE 754 银行家舍入规则（half-to-even）就近取整。",
        principle_zh="当小数部分正好为 0.5 时向最接近的偶数取整（如 0.5→0，1.5→2，2.5→2），避免系统性正偏。",
        formula_latex=r"Y[i] = \text{round\_even}(X[i])",
        step_latex_fn=lambda x, a, y: rf"\text{{round}}({x}) = {y}",
        compute_fn=lambda arr, a: np.rint(arr),
        default_values=[[0.5, 1.5, 2.5], [-1.5, -2.4, 3.7]],
        enable_curve=True,
        code_numpy="y = np.rint(x)", code_pytorch="y = torch.round(x)",
    ),
    UnaryOpConfig(
        op_type="Sqrt", zh_name="平方根", aliases=["sqrt", "开方", "根号"], categories=["基础数学"],
        summary_zh="逐元素计算算术平方根 √x（要求 x >= 0）。",
        principle_zh="计算非负实数的平方根，常见于 LayerNorm 标准差与注意力缩放分母。",
        formula_latex=r"Y[i] = \sqrt{X[i]}",
        step_latex_fn=lambda x, a, y: rf"\sqrt{{{x}}} \approx {y}",
        compute_fn=lambda arr, a: np.sqrt(arr),
        default_values=[[0.0, 1.0, 2.0], [4.0, 9.0, 16.0]],
        enable_curve=True, curve_domain=(0.0, 16.0), domain_check_fn=_chk_non_neg,
        code_numpy="y = np.sqrt(x)", code_pytorch="y = torch.sqrt(x)",
    ),
    UnaryOpConfig(
        op_type="Reciprocal", zh_name="倒数", aliases=["reciprocal", "求倒", "1/x"], categories=["基础数学"],
        summary_zh="逐元素计算倒数 1 / x（要求 x != 0）。",
        principle_zh="将除法 a/b 改写为 a * Reciprocal(b) 是端侧编译器优化高频操作；注意在接近 0 处动态范围急剧放大。",
        formula_latex=r"Y[i] = \frac{1}{X[i]}",
        step_latex_fn=lambda x, a, y: rf"\frac{{1}}{{{x}}} \approx {y}",
        compute_fn=lambda arr, a: np.reciprocal(arr),
        default_values=[[-4.0, -2.0, -0.5], [0.5, 2.0, 5.0]],
        enable_curve=True, curve_domain=(-4.0, 4.0), domain_check_fn=_chk_nonzero,
        code_numpy="y = np.reciprocal(x)", code_pytorch="y = torch.reciprocal(x)",
        deployment_notes_zh="RK3588 / RK1820 提示：正数域大动态范围的 Reciprocal 量化易失真，常需保留 FP16 或结合上下游常数折叠。",
    ),
    UnaryOpConfig(
        op_type="Log", zh_name="自然对数", aliases=["log", "ln", "对数"], categories=["基础数学"],
        summary_zh="逐元素计算以 e 为底的自然对数 ln(x)（要求 x > 0）。",
        principle_zh="Exp 的反函数，用于对数概率和损失计算。",
        formula_latex=r"Y[i] = \ln(X[i])",
        step_latex_fn=lambda x, a, y: rf"\ln({x}) \approx {y}",
        compute_fn=lambda arr, a: np.log(arr),
        default_values=[[0.25, 0.5, 1.0], [2.0, 2.7183, 10.0]],
        enable_curve=True, curve_domain=(0.1, 10.0), domain_check_fn=_chk_pos,
        code_numpy="y = np.log(x)", code_pytorch="y = torch.log(x)",
    ),
    UnaryOpConfig(
        op_type="Erf", zh_name="高斯误差函数", aliases=["erf", "误差函数"], categories=["基础数学"],
        summary_zh="逐元素计算误差函数 erf(x)，常作为 Gelu 的核心构成算子。",
        principle_zh="定义 erf(x) = (2/√π) ∫₀ˣ e^(-t²) dt，取值严格落在 (-1, 1)。",
        formula_latex=r"Y[i] = \text{erf}(X[i]) = \frac{2}{\sqrt{\pi}}\int_0^{X[i]} e^{-t^2} dt",
        step_latex_fn=lambda x, a, y: rf"\text{{erf}}({x}) \approx {y}",
        compute_fn=lambda arr, a: _erf_vec(arr).astype(arr.dtype),
        default_values=[[-2.0, -1.0, 0.0], [0.5, 1.0, 2.0]],
        enable_curve=True,
        code_numpy="from scipy.special import erf; y = erf(x)", code_pytorch="y = torch.erf(x)",
    ),
    UnaryOpConfig(
        op_type="Identity", zh_name="恒等透传", aliases=["identity", "直通"], categories=["基础数学", "形状与重排"],
        summary_zh="原封不动复制输出输入张量（常用于模型导出占位或分支对齐）。",
        principle_zh="逻辑上不改变张量形状、数据类型与任何元素数值。",
        formula_latex=r"Y = X",
        step_latex_fn=lambda x, a, y: rf"{x} \to {y}",
        compute_fn=lambda arr, a: arr.copy(),
        default_values=[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        allowed_dtypes="any",
        code_numpy="y = x.copy()", code_pytorch="y = x.clone()",
    ),
    UnaryOpConfig(
        op_type="Sin", zh_name="正弦", aliases=["sin", "正弦函数"], categories=["基础数学"],
        summary_zh="逐元素计算弧度正弦 sin(x)，常用于位置编码。",
        principle_zh="周期性三角函数，输出范围 [-1, 1]。在 Transformer / RoPE 正余弦编码中高频出现。",
        formula_latex=r"Y[i] = \sin(X[i])",
        step_latex_fn=lambda x, a, y: rf"\sin({x}) \approx {y}",
        compute_fn=lambda arr, a: np.sin(arr),
        default_values=[[-3.1416, -1.5708, 0.0], [0.5236, 1.5708, 3.1416]],
        enable_curve=True, curve_domain=(-6.28, 6.28),
        code_numpy="y = np.sin(x)", code_pytorch="y = torch.sin(x)",
    ),
    UnaryOpConfig(
        op_type="Cos", zh_name="余弦", aliases=["cos", "余弦函数"], categories=["基础数学"],
        summary_zh="逐元素计算弧度余弦 cos(x)。",
        principle_zh="周期性三角函数，输出范围 [-1, 1]。与 Sin 配合构造旋转位置编码。",
        formula_latex=r"Y[i] = \cos(X[i])",
        step_latex_fn=lambda x, a, y: rf"\cos({x}) \approx {y}",
        compute_fn=lambda arr, a: np.cos(arr),
        default_values=[[-3.1416, -1.5708, 0.0], [1.0472, 1.5708, 3.1416]],
        enable_curve=True, curve_domain=(-6.28, 6.28),
        code_numpy="y = np.cos(x)", code_pytorch="y = torch.cos(x)",
    ),
    UnaryOpConfig(
        op_type="Tan", zh_name="正切", aliases=["tan", "正切函数"], categories=["基础数学"],
        summary_zh="逐元素计算弧度正切 tan(x) = sin(x)/cos(x)。",
        principle_zh="周期为 π 的三角函数，注意在 ±π/2 处存在渐近奇点。",
        formula_latex=r"Y[i] = \tan(X[i])",
        step_latex_fn=lambda x, a, y: rf"\tan({x}) \approx {y}",
        compute_fn=lambda arr, a: np.tan(arr),
        default_values=[[-1.0, -0.5, 0.0], [0.5, 0.7854, 1.0]],
        enable_curve=True, curve_domain=(-1.3, 1.3),
        code_numpy="y = np.tan(x)", code_pytorch="y = torch.tan(x)",
    ),
    UnaryOpConfig(
        op_type="Asin", zh_name="反正弦", aliases=["asin", "arcsin"], categories=["基础数学"],
        summary_zh="逐元素计算反正弦 arcsin(x)（定义域 [-1, 1]）。",
        principle_zh="输出主值区间 [-π/2, π/2]（弧度）。",
        formula_latex=r"Y[i] = \arcsin(X[i])",
        step_latex_fn=lambda x, a, y: rf"\arcsin({x}) \approx {y}",
        compute_fn=lambda arr, a: np.arcsin(arr),
        default_values=[[-1.0, -0.5, 0.0], [0.25, 0.5, 1.0]],
        enable_curve=True, curve_domain=(-1.0, 1.0), domain_check_fn=_chk_unit_closed,
        code_numpy="y = np.arcsin(x)", code_pytorch="y = torch.asin(x)",
    ),
    UnaryOpConfig(
        op_type="Acos", zh_name="反余弦", aliases=["acos", "arccos"], categories=["基础数学"],
        summary_zh="逐元素计算反余弦 arccos(x)（定义域 [-1, 1]）。",
        principle_zh="输出主值区间 [0, π]（弧度），常用于夹角几何计算。",
        formula_latex=r"Y[i] = \arccos(X[i])",
        step_latex_fn=lambda x, a, y: rf"\arccos({x}) \approx {y}",
        compute_fn=lambda arr, a: np.arccos(arr),
        default_values=[[-1.0, -0.5, 0.0], [0.25, 0.5, 1.0]],
        enable_curve=True, curve_domain=(-1.0, 1.0), domain_check_fn=_chk_unit_closed,
        code_numpy="y = np.arccos(x)", code_pytorch="y = torch.acos(x)",
    ),
    UnaryOpConfig(
        op_type="Atan", zh_name="反正切", aliases=["atan", "arctan"], categories=["基础数学"],
        summary_zh="逐元素计算反正切 arctan(x)。",
        principle_zh="定义域为全体实数，输出严格在 (-π/2, π/2)。",
        formula_latex=r"Y[i] = \arctan(X[i])",
        step_latex_fn=lambda x, a, y: rf"\arctan({x}) \approx {y}",
        compute_fn=lambda arr, a: np.arctan(arr),
        default_values=[[-2.0, -1.0, 0.0], [0.5, 1.0, 2.0]],
        enable_curve=True,
        code_numpy="y = np.arctan(x)", code_pytorch="y = torch.atan(x)",
    ),
    UnaryOpConfig(
        op_type="Sinh", zh_name="双曲正弦", aliases=["sinh"], categories=["基础数学"],
        summary_zh="逐元素计算双曲正弦 sinh(x) = (e^x - e^-x)/2。",
        principle_zh="奇函数，随 |x| 增大呈指数增长。",
        formula_latex=r"Y[i] = \sinh(X[i]) = \frac{e^{X[i]} - e^{-X[i]}}{2}",
        step_latex_fn=lambda x, a, y: rf"\sinh({x}) \approx {y}",
        compute_fn=lambda arr, a: np.sinh(arr),
        default_values=[[-2.0, -1.0, 0.0], [0.5, 1.0, 2.0]],
        enable_curve=True, curve_domain=(-3.0, 3.0),
        code_numpy="y = np.sinh(x)", code_pytorch="y = torch.sinh(x)",
    ),
    UnaryOpConfig(
        op_type="Cosh", zh_name="双曲余弦", aliases=["cosh"], categories=["基础数学"],
        summary_zh="逐元素计算双曲余弦 cosh(x) = (e^x + e^-x)/2。",
        principle_zh="偶函数，最小值为 cosh(0) = 1。",
        formula_latex=r"Y[i] = \cosh(X[i]) = \frac{e^{X[i]} + e^{-X[i]}}{2}",
        step_latex_fn=lambda x, a, y: rf"\cosh({x}) \approx {y}",
        compute_fn=lambda arr, a: np.cosh(arr),
        default_values=[[-2.0, -1.0, 0.0], [0.5, 1.0, 2.0]],
        enable_curve=True, curve_domain=(-3.0, 3.0),
        code_numpy="y = np.cosh(x)", code_pytorch="y = torch.cosh(x)",
    ),
    UnaryOpConfig(
        op_type="Asinh", zh_name="反双曲正弦", aliases=["asinh", "arcsinh"], categories=["基础数学"],
        summary_zh="逐元素计算反双曲正弦 asinh(x) = ln(x + √(x²+1))。",
        principle_zh="定义域为全体实数，具有平滑对数压缩特性。",
        formula_latex=r"Y[i] = \text{asinh}(X[i])",
        step_latex_fn=lambda x, a, y: rf"\text{{asinh}}({x}) \approx {y}",
        compute_fn=lambda arr, a: np.arcsinh(arr),
        default_values=[[-2.0, -1.0, 0.0], [0.5, 1.0, 2.0]],
        enable_curve=True,
        code_numpy="y = np.arcsinh(x)", code_pytorch="y = torch.asinh(x)",
    ),
    UnaryOpConfig(
        op_type="Acosh", zh_name="反双曲余弦", aliases=["acosh", "arccosh"], categories=["基础数学"],
        summary_zh="逐元素计算反双曲余弦 acosh(x)（要求 x >= 1）。",
        principle_zh="定义域 x >= 1，acosh(1) = 0。",
        formula_latex=r"Y[i] = \text{acosh}(X[i])",
        step_latex_fn=lambda x, a, y: rf"\text{{acosh}}({x}) \approx {y}",
        compute_fn=lambda arr, a: np.arccosh(arr),
        default_values=[[1.0, 1.5, 2.0], [3.0, 5.0, 10.0]],
        enable_curve=True, curve_domain=(1.0, 10.0), domain_check_fn=_chk_ge_one,
        code_numpy="y = np.arccosh(x)", code_pytorch="y = torch.acosh(x)",
    ),
    UnaryOpConfig(
        op_type="Atanh", zh_name="反双曲正切", aliases=["atanh", "arctanh"], categories=["基础数学"],
        summary_zh="逐元素计算反双曲正切 atanh(x)（要求 -1 < x < 1）。",
        principle_zh="tanh 的逆函数，在接近 ±1 时迅速趋向 ±∞。",
        formula_latex=r"Y[i] = \text{atanh}(X[i]) = \frac{1}{2}\ln\frac{1+X[i]}{1-X[i]}",
        step_latex_fn=lambda x, a, y: rf"\text{{atanh}}({x}) \approx {y}",
        compute_fn=lambda arr, a: np.arctanh(arr),
        default_values=[[-0.9, -0.5, 0.0], [0.25, 0.5, 0.9]],
        enable_curve=True, curve_domain=(-0.95, 0.95), domain_check_fn=_chk_unit_open,
        code_numpy="y = np.arctanh(x)", code_pytorch="y = torch.atanh(x)",
    ),
    UnaryOpConfig(
        op_type="IsNaN", zh_name="是否 NaN", aliases=["isnan", "空值检测"], categories=["比较与逻辑"],
        summary_zh="逐元素检查是否为 NaN，输出布尔张量。",
        principle_zh="仅当元素为 IEEE 754 NaN 时输出 True。",
        formula_latex=r"Y[i] = \text{isNaN}(X[i])",
        step_latex_fn=lambda x, a, y: rf"\text{{isNaN}}({x}) = {y}",
        compute_fn=lambda arr, a: np.isnan(arr),
        default_values=[[0.0, 1.5, -2.0], [3.0, 0.0, -0.5]],
        out_dtype_override="BOOL",
        code_numpy="y = np.isnan(x)", code_pytorch="y = torch.isnan(x)",
    ),
    UnaryOpConfig(
        op_type="IsInf", zh_name="是否无穷大", aliases=["isinf", "无穷检测"], categories=["比较与逻辑"],
        summary_zh="逐元素检查是否为正无穷或负无穷，支持 detect_positive / detect_negative 属性。",
        principle_zh="用于检测 FP16/FP32 上溢产生的 +Inf 或 -Inf。",
        formula_latex=r"Y[i] = \text{isInf}(X[i])",
        step_latex_fn=lambda x, a, y: rf"\text{{isInf}}({x}) = {y}",
        compute_fn=lambda arr, a: (
            (np.isposinf(arr) if int(a.get("detect_positive", 1)) else np.zeros_like(arr, dtype=bool))
            | (np.isneginf(arr) if int(a.get("detect_negative", 1)) else np.zeros_like(arr, dtype=bool))
        ),
        default_values=[[0.0, 100.0, -100.0], [1.0, -0.5, 65504.0]],
        out_dtype_override="BOOL", default_opset=20,
        attr_schemas=[
            AttrSchema(name="detect_positive", type="int", default=1, options=[0, 1], description_zh="是否检测 +Inf。"),
            AttrSchema(name="detect_negative", type="int", default=1, options=[0, 1], description_zh="是否检测 -Inf。"),
        ],
        default_attrs={"detect_positive": 1, "detect_negative": 1},
        code_numpy="y = np.isinf(x)", code_pytorch="y = torch.isinf(x)",
    ),

    # 2. Activations with interactive curves
    UnaryOpConfig(
        op_type="Relu", zh_name="线性整流激活", aliases=["relu", "整流", "max(0,x)"], categories=["激活"],
        summary_zh="逐元素计算 max(0, x)，负数截断为 0，正数保持不变。",
        principle_zh="深度学习最经典的非饱和激活函数：正区梯度恒为 1，负区严格置零产生稀疏激活。",
        formula_latex=r"Y[i] = \max(0, X[i])",
        step_latex_fn=lambda x, a, y: rf"\max(0, {x}) = {y}",
        compute_fn=lambda arr, a: np.maximum(0, arr),
        default_values=[[-3.0, -1.0, 0.0], [0.5, 2.0, 4.5]],
        allowed_dtypes="numeric", enable_curve=True,
        code_numpy="y = np.maximum(0, x)", code_pytorch="y = torch.relu(x)",
        deployment_notes_zh="RK3588 / RK1820 提示：Relu 几乎零开销，可与前面的 Conv / Add 直接融合在 NPU 累加器后级完成。",
    ),
    UnaryOpConfig(
        op_type="Sigmoid", zh_name="Sigmoid 激活", aliases=["sigmoid", "逻辑函数", "概率映射"], categories=["激活"],
        summary_zh="将实数映射到 (0, 1) 区间：1 / (1 + e^-x)。",
        principle_zh="常用于二分类概率输出或门控系数（LSTM/GRU、注意力门控）。两端输入较大时梯度趋近于 0。",
        formula_latex=r"Y[i] = \frac{1}{1 + e^{-X[i]}}",
        step_latex_fn=lambda x, a, y: rf"\frac{{1}}{{1 + e^{{-({x})}}}} \approx {y}",
        compute_fn=lambda arr, a: (1.0 / (1.0 + np.exp(-arr.astype(np.float64)))).astype(arr.dtype),
        default_values=[[-4.0, -1.0, 0.0], [1.0, 2.0, 4.0]],
        enable_curve=True, curve_domain=(-6.0, 6.0),
        code_numpy="y = 1.0 / (1.0 + np.exp(-x))", code_pytorch="y = torch.sigmoid(x)",
    ),
    UnaryOpConfig(
        op_type="Tanh", zh_name="双曲正切激活", aliases=["tanh", "双曲正切"], categories=["激活"],
        summary_zh="将实数映射到 (-1, 1) 区间，零中心对称。",
        principle_zh="tanh(x) = (e^x - e^-x)/(e^x + e^-x)，常用于循环网络状态激活和坐标回归。",
        formula_latex=r"Y[i] = \tanh(X[i]) = \frac{e^{X[i]} - e^{-X[i]}}{e^{X[i]} + e^{-X[i]}}",
        step_latex_fn=lambda x, a, y: rf"\tanh({x}) \approx {y}",
        compute_fn=lambda arr, a: np.tanh(arr),
        default_values=[[-3.0, -1.0, 0.0], [0.5, 1.0, 3.0]],
        enable_curve=True,
        code_numpy="y = np.tanh(x)", code_pytorch="y = torch.tanh(x)",
    ),
    UnaryOpConfig(
        op_type="LeakyRelu", zh_name="带泄露 ReLU", aliases=["leakyrelu", "lrelu", "泄露relu"], categories=["激活"],
        summary_zh="负半轴保留小斜率 alpha * x，缓解 ReLU 神经元死亡。",
        principle_zh="当 x >= 0 时输出 x；当 x < 0 时输出 alpha * x（默认 alpha=0.01，检测模型常用 0.1）。",
        formula_latex=r"Y[i] = \begin{cases} X[i] & X[i] \ge 0 \\ \alpha X[i] & X[i] < 0 \end{cases}",
        step_latex_fn=lambda x, a, y: rf"\text{{LeakyRelu}}_{{\alpha={a.get('alpha', 0.01)}}}({x}) = {y}",
        compute_fn=lambda arr, a: np.where(arr >= 0, arr, arr * float(a.get("alpha", 0.01))).astype(arr.dtype),
        default_values=[[-4.0, -2.0, 0.0], [1.0, 2.5, 4.0]],
        attr_schemas=[AttrSchema(name="alpha", type="float", default=0.1, description_zh="负半轴斜率 alpha。")],
        default_attrs={"alpha": 0.1}, enable_curve=True,
        code_numpy="y = np.where(x >= 0, x, alpha * x)", code_pytorch="y = F.leaky_relu(x, negative_slope=alpha)",
    ),
    UnaryOpConfig(
        op_type="Elu", zh_name="指数线性单元", aliases=["elu"], categories=["激活"],
        summary_zh="负半轴使用 alpha * (e^x - 1) 平滑饱和至 -alpha。",
        principle_zh="在 x=0 处连续，且负值均值接近零有助于加速收敛。",
        formula_latex=r"Y[i] = \begin{cases} X[i] & X[i] \ge 0 \\ \alpha (e^{X[i]} - 1) & X[i] < 0 \end{cases}",
        step_latex_fn=lambda x, a, y: rf"\text{{ELU}}({x}) \approx {y}",
        compute_fn=lambda arr, a: np.where(arr >= 0, arr, float(a.get("alpha", 1.0)) * (np.exp(np.minimum(arr, 20.0)) - 1.0)).astype(arr.dtype),
        default_values=[[-3.0, -1.0, 0.0], [0.5, 1.5, 3.0]],
        attr_schemas=[AttrSchema(name="alpha", type="float", default=1.0, description_zh="负区缩放系数 alpha。")],
        default_attrs={"alpha": 1.0}, enable_curve=True,
        code_numpy="y = np.where(x >= 0, x, alpha * (np.exp(x) - 1))", code_pytorch="y = F.elu(x, alpha=alpha)",
    ),
    UnaryOpConfig(
        op_type="Selu", zh_name="自归一化指数线性单元", aliases=["selu"], categories=["激活"],
        summary_zh="带固定缩放因子 gamma 与 alpha 的 ELU，使深层激活自动趋近零均值单位方差。",
        principle_zh="默认 gamma ≈ 1.050701, alpha ≈ 1.673263。",
        formula_latex=r"Y[i] = \gamma \cdot \begin{cases} X[i] & X[i] > 0 \\ \alpha (e^{X[i]} - 1) & X[i] \le 0 \end{cases}",
        step_latex_fn=lambda x, a, y: rf"\text{{SELU}}({x}) \approx {y}",
        compute_fn=lambda arr, a: (
            float(a.get("gamma", 1.0507009873554805))
            * np.where(arr > 0, arr, float(a.get("alpha", 1.6732632423543772)) * (np.exp(np.minimum(arr, 20.0)) - 1.0))
        ).astype(arr.dtype),
        default_values=[[-2.0, -1.0, 0.0], [0.5, 1.0, 2.0]],
        attr_schemas=[
            AttrSchema(name="alpha", type="float", default=1.6732632423543772, description_zh="负区系数 alpha。"),
            AttrSchema(name="gamma", type="float", default=1.0507009873554805, description_zh="整体缩放系数 gamma。"),
        ],
        default_attrs={"alpha": 1.6732632423543772, "gamma": 1.0507009873554805}, enable_curve=True,
        code_pytorch="y = F.selu(x)",
    ),
    UnaryOpConfig(
        op_type="Celu", zh_name="连续可微 ELU", aliases=["celu"], categories=["激活"],
        summary_zh="max(0, x) + min(0, alpha * (exp(x/alpha) - 1))，在 x=0 处一阶导数连续。",
        principle_zh="通过 x/alpha 保证正负区间在 x=0 处左右导数同为 1。",
        formula_latex=r"Y[i] = \max(0, x) + \min(0, \alpha (e^{x/\alpha} - 1))",
        step_latex_fn=lambda x, a, y: rf"\text{{CELU}}({x}) \approx {y}",
        compute_fn=lambda arr, a: (np.maximum(0.0, arr) + np.minimum(0.0, float(a.get("alpha", 1.0)) * (np.exp(np.minimum(arr / float(a.get("alpha", 1.0)), 20.0)) - 1.0))).astype(arr.dtype),
        default_values=[[-2.0, -1.0, 0.0], [0.5, 1.5, 3.0]],
        attr_schemas=[AttrSchema(name="alpha", type="float", default=1.0, description_zh="平滑尺度 alpha (非零)。")],
        default_attrs={"alpha": 1.0}, default_opset=12, enable_curve=True,
        code_pytorch="y = F.celu(x, alpha=alpha)",
    ),
    UnaryOpConfig(
        op_type="Gelu", zh_name="高斯误差线性单元", aliases=["gelu", "高斯激活"], categories=["激活", "Transformer 相关"],
        summary_zh="Transformer 标配激活函数：x * Φ(x)，支持精确 erf 与 tanh 近似两种模式。",
        principle_zh="按输入数值落在高斯累积分布下的概率对输入加权门控。",
        formula_latex=r"Y[i] = \frac{1}{2} X[i]\left(1 + \text{erf}\left(\frac{X[i]}{\sqrt{2}}\right)\right)",
        step_latex_fn=lambda x, a, y: rf"\text{{GELU}}({x}) \approx {y}",
        compute_fn=lambda arr, a: (
            (0.5 * arr.astype(np.float64) * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (arr.astype(np.float64) + 0.044715 * (arr.astype(np.float64) ** 3))))).astype(arr.dtype)
            if str(a.get("approximate", "none")) == "tanh"
            else (0.5 * arr.astype(np.float64) * (1.0 + _erf_vec(arr.astype(np.float64) / math.sqrt(2.0)))).astype(arr.dtype)
        ),
        default_values=[[-2.5, -1.0, 0.0], [0.5, 1.5, 3.0]],
        attr_schemas=[AttrSchema(name="approximate", type="string", default="none", options=["none", "tanh"], description_zh="计算方式：none（精确 erf）或 tanh（近似）。")],
        default_attrs={"approximate": "none"}, default_opset=20, enable_curve=True,
        code_pytorch="y = F.gelu(x, approximate=approximate)",
    ),
    UnaryOpConfig(
        op_type="HardSigmoid", zh_name="分段线性 Sigmoid", aliases=["hardsigmoid", "硬sigmoid"], categories=["激活"],
        summary_zh="用三段折线 max(0, min(1, alpha*x + beta)) 近似 Sigmoid，省去指数计算。",
        principle_zh="MobileNetV3 等端侧轻量化网络使用 HardSigmoid 避免 Exp 开销。",
        formula_latex=r"Y[i] = \max(0, \min(1, \alpha X[i] + \beta))",
        step_latex_fn=lambda x, a, y: rf"\text{{clip}}({a.get('alpha', 0.2)}\cdot {x}+{a.get('beta', 0.5)}, 0, 1) = {y}",
        compute_fn=lambda arr, a: np.clip(float(a.get("alpha", 0.2)) * arr + float(a.get("beta", 0.5)), 0.0, 1.0).astype(arr.dtype),
        default_values=[[-4.0, -2.5, -1.0], [0.0, 1.5, 3.5]],
        attr_schemas=[
            AttrSchema(name="alpha", type="float", default=0.2, description_zh="斜率 alpha。"),
            AttrSchema(name="beta", type="float", default=0.5, description_zh="偏置 beta。"),
        ],
        default_attrs={"alpha": 0.2, "beta": 0.5}, enable_curve=True,
        code_pytorch="y = F.hardsigmoid(x)",
    ),
    UnaryOpConfig(
        op_type="HardSwish", zh_name="分段线性 Swish", aliases=["hardswish", "hswish"], categories=["激活"],
        summary_zh="计算 x * max(0, min(1, x/6 + 0.5))，无指数运算的轻量自门控激活。",
        principle_zh="MobileNetV3 / YOLOv8-lite 等端侧网络用来代替 Swish/SiLU，利于定点/低比特加速。",
        formula_latex=r"Y[i] = X[i] \cdot \max\left(0, \min\left(1, \frac{X[i]}{6} + 0.5\right)\right)",
        step_latex_fn=lambda x, a, y: rf"\text{{HardSwish}}({x}) \approx {y}",
        compute_fn=lambda arr, a: (arr * np.clip(arr / 6.0 + 0.5, 0.0, 1.0)).astype(arr.dtype),
        default_values=[[-4.0, -2.0, 0.0], [1.0, 3.0, 5.0]],
        default_opset=14, enable_curve=True,
        code_pytorch="y = F.hardswish(x)",
    ),
    UnaryOpConfig(
        op_type="Mish", zh_name="Mish 激活", aliases=["mish"], categories=["激活"],
        summary_zh="平滑非单调激活函数：x * tanh(ln(1 + e^x))。",
        principle_zh="在负值区有轻微下探，正值区无上界，常用于 YOLOv4/v5 检测头。",
        formula_latex=r"Y[i] = X[i] \cdot \tanh(\ln(1 + e^{X[i]}))",
        step_latex_fn=lambda x, a, y: rf"\text{{Mish}}({x}) \approx {y}",
        compute_fn=lambda arr, a: (arr.astype(np.float64) * np.tanh(np.log1p(np.exp(np.minimum(arr.astype(np.float64), 20.0))))).astype(arr.dtype),
        default_values=[[-3.0, -1.0, 0.0], [0.5, 1.5, 3.0]],
        default_opset=18, enable_curve=True,
        code_pytorch="y = F.mish(x)",
    ),
    UnaryOpConfig(
        op_type="Softplus", zh_name="Softplus 激活", aliases=["softplus"], categories=["激活"],
        summary_zh="ReLU 的光滑可导近似：ln(1 + e^x)。",
        principle_zh="输出严格大于 0，常用于预测方差或正尺度参数。",
        formula_latex=r"Y[i] = \ln(1 + e^{X[i]})",
        step_latex_fn=lambda x, a, y: rf"\ln(1 + e^{{{x}}}) \approx {y}",
        compute_fn=lambda arr, a: np.logaddexp(0.0, arr.astype(np.float64)).astype(arr.dtype),
        default_values=[[-3.0, -1.0, 0.0], [1.0, 2.0, 4.0]],
        enable_curve=True,
        code_pytorch="y = F.softplus(x)",
    ),
    UnaryOpConfig(
        op_type="Softsign", zh_name="Softsign 激活", aliases=["softsign"], categories=["激活"],
        summary_zh="有理函数光滑激活：x / (1 + |x|)，输出范围 (-1, 1)。",
        principle_zh="比 tanh 饱和更慢，梯度衰减更平缓。",
        formula_latex=r"Y[i] = \frac{X[i]}{1 + |X[i]|}",
        step_latex_fn=lambda x, a, y: rf"\frac{{{x}}}{{1 + |{x}|}} \approx {y}",
        compute_fn=lambda arr, a: (arr / (1.0 + np.abs(arr))).astype(arr.dtype),
        default_values=[[-4.0, -1.0, 0.0], [1.0, 2.0, 4.0]],
        enable_curve=True,
        code_pytorch="y = F.softsign(x)",
    ),
    UnaryOpConfig(
        op_type="Swish", zh_name="Swish / SiLU 激活", aliases=["swish", "silu"], categories=["激活"],
        summary_zh="自门控光滑激活函数：x * sigmoid(alpha * x)（alpha=1 时即 SiLU）。",
        principle_zh="现代 CNN (YOLOv8/ConvNeXt) 与 LLM (SwiGLU) 核心非线性单元。",
        formula_latex=r"Y[i] = \frac{X[i]}{1 + e^{-\alpha X[i]}}",
        step_latex_fn=lambda x, a, y: rf"{x}\cdot\sigma({a.get('alpha', 1.0)}\cdot {x}) \approx {y}",
        compute_fn=lambda arr, a: (arr.astype(np.float64) / (1.0 + np.exp(-float(a.get("alpha", 1.0)) * arr.astype(np.float64)))).astype(arr.dtype),
        default_values=[[-3.0, -1.0, 0.0], [0.5, 1.5, 3.0]],
        attr_schemas=[AttrSchema(name="alpha", type="float", default=1.0, description_zh="门控温度系数 alpha。")],
        default_attrs={"alpha": 1.0}, default_opset=24, enable_curve=True,
        code_pytorch="y = F.silu(x)",
    ),
    UnaryOpConfig(
        op_type="Shrink", zh_name="软阈值收缩", aliases=["shrink", "软阈值"], categories=["激活"],
        summary_zh="绝对值小于等于 lambd 置零，大于 lambd 向零收缩 bias。",
        principle_zh="常用于稀疏编码与可学习去噪收缩层。",
        formula_latex=r"Y[i] = \begin{cases} X[i]-b & X[i] > \lambda \\ X[i]+b & X[i] < -\lambda \\ 0 & |X[i]| \le \lambda \end{cases}",
        step_latex_fn=lambda x, a, y: rf"\text{{Shrink}}({x}) = {y}",
        compute_fn=lambda arr, a: np.where(
            arr < -float(a.get("lambd", 0.5)),
            arr + float(a.get("bias", 0.0)),
            np.where(arr > float(a.get("lambd", 0.5)), arr - float(a.get("bias", 0.0)), 0.0),
        ).astype(arr.dtype),
        default_values=[[-2.0, -0.3, 0.0], [0.4, 1.2, 3.0]],
        attr_schemas=[
            AttrSchema(name="bias", type="float", default=0.0, description_zh="收缩偏移 bias。"),
            AttrSchema(name="lambd", type="float", default=0.5, description_zh="死区阈值 lambd。"),
        ],
        default_attrs={"bias": 0.0, "lambd": 0.5}, enable_curve=True,
        code_pytorch="y = F.softshrink(x, lambd=lambd)",
    ),
    UnaryOpConfig(
        op_type="ThresholdedRelu", zh_name="阈值 ReLU", aliases=["thresholdedrelu"], categories=["激活"],
        summary_zh="大于阈值 alpha 保留原值，小于等于 alpha 置为 0。",
        principle_zh="ReLU 的泛化版本（alpha=0 即标准 ReLU）。",
        formula_latex=r"Y[i] = \begin{cases} X[i] & X[i] > \alpha \\ 0 & X[i] \le \alpha \end{cases}",
        step_latex_fn=lambda x, a, y: rf"\text{{TRelu}}_{{\alpha={a.get('alpha', 1.0)}}}({x}) = {y}",
        compute_fn=lambda arr, a: np.where(arr > float(a.get("alpha", 1.0)), arr, 0.0).astype(arr.dtype),
        default_values=[[-1.0, 0.5, 1.0], [1.2, 2.0, 3.5]],
        attr_schemas=[AttrSchema(name="alpha", type="float", default=1.0, description_zh="激活阈值 alpha。")],
        default_attrs={"alpha": 1.0}, enable_curve=True,
        code_pytorch="y = F.threshold(x, threshold=alpha, value=0.0)",
    ),

    # 3. Logic / Bitwise / Dropout
    UnaryOpConfig(
        op_type="Not", zh_name="逻辑非", aliases=["not", "逻辑取反"], categories=["比较与逻辑"],
        summary_zh="对布尔张量逐元素执行逻辑非运算。",
        principle_zh="True 变为 False，False 变为 True。",
        formula_latex=r"Y[i] = \neg X[i]",
        step_latex_fn=lambda x, a, y: rf"\neg {x} = {y}",
        compute_fn=lambda arr, a: np.logical_not(arr),
        default_values=[[True, False, True], [False, False, True]],
        default_dtype="BOOL", allowed_dtypes="bool",
        code_numpy="y = np.logical_not(x)", code_pytorch="y = torch.logical_not(x)",
    ),
    UnaryOpConfig(
        op_type="BitwiseNot", zh_name="按位取反", aliases=["bitwisenot", "按位非", "~x"], categories=["比较与逻辑"],
        summary_zh="对整数张量每个元素按二进制补码逐位取反。",
        principle_zh="有符号补码按位取反满足 ~x = -(x + 1)。",
        formula_latex=r"Y[i] = \sim X[i]",
        step_latex_fn=lambda x, a, y: rf"\sim({x}) = {y}",
        compute_fn=lambda arr, a: np.bitwise_not(arr),
        default_values=[[0, 1, 5], [-1, -2, 15]],
        default_dtype="INT32", allowed_dtypes="int", default_opset=18,
        code_numpy="y = np.bitwise_not(x)", code_pytorch="y = torch.bitwise_not(x)",
    ),
    UnaryOpConfig(
        op_type="Dropout", zh_name="随机失活（推理透传）", aliases=["dropout", "失活"], categories=["激活"],
        summary_zh="在推理（eval）模式下不做随机置零，直接透传输入张量。",
        principle_zh="ONNX 导出推理图中的 Dropout（training_mode=False）等价于恒等映射 Y = X。",
        formula_latex=r"Y = X \quad (\text{推理模式 } \text{training\_mode}=\text{False})",
        step_latex_fn=lambda x, a, y: rf"\text{{Dropout}}_{{\text{{eval}}}}({x}) = {y}",
        compute_fn=lambda arr, a: arr.copy(),
        default_values=[[1.0, -2.0, 3.5], [0.0, 4.0, -1.5]],
        default_opset=13,
        code_pytorch="y = F.dropout(x, p=0.5, training=False)",
    ),
]

for _cfg in _UNARY_CONFIGS:
    register_operator_instance(UnaryElementwiseOperator(_cfg))
