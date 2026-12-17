"""Template 2: Reusable binary elementwise with ONNX multidirectional broadcasting."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable
import numpy as np

from ...core.registry import register_operator_instance
from ...core.tensor_utils import (
    MAX_ANIMATION_STEPS,
    clean_scalar,
    compute_linear_index,
    coords_from_linear,
    is_int_dtype,
    ndarray_to_tensor_data,
    np_dtype_of,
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


def broadcast_shapes(sa: list[int], sb: list[int]) -> tuple[list[int] | None, str | None]:
    max_len = max(len(sa), len(sb))
    pa = [1] * (max_len - len(sa)) + list(sa)
    pb = [1] * (max_len - len(sb)) + list(sb)
    out: list[int] = []
    for i, (da, db) in enumerate(zip(pa, pb)):
        if da == db:
            out.append(da)
        elif da == 1:
            out.append(db)
        elif db == 1:
            out.append(da)
        else:
            return None, f"广播不兼容：对齐后第 {i} 维分别为 {da} 和 {db}（既不相等也都不为 1）。"
    return out, None


def map_broadcast_coords(out_coords: list[int], orig_shape: list[int]) -> list[int]:
    if not orig_shape:
        return []
    offset = len(out_coords) - len(orig_shape)
    return [0 if orig_shape[i] == 1 else out_coords[offset + i] for i in range(len(orig_shape))]


@dataclass
class BinaryOpConfig:
    op_type: str
    zh_name: str
    aliases: list[str]
    categories: list[str]
    summary_zh: str
    principle_zh: str
    formula_latex: str
    step_latex_fn: Callable[[Any, Any, dict[str, Any], Any], str]
    compute_fn: Callable[[np.ndarray, np.ndarray, dict[str, Any]], np.ndarray]
    default_a: list[Any]
    default_b: list[Any]
    broadcast_b: list[Any] | None = None
    input_names: tuple[str, str] = ("A", "B")
    default_dtype: str = "FLOAT"
    allowed_dtypes: str = "numeric"  # "numeric" | "float" | "int" | "uint" | "bool"
    out_dtype_override: str | None = None
    default_opset: int = 18
    min_opset: int = 1
    attr_schemas: list[AttrSchema] = field(default_factory=list)
    default_attrs: dict[str, Any] = field(default_factory=dict)
    extra_check_fn: Callable[[np.ndarray, np.ndarray, dict[str, Any]], str | None] | None = None
    symbol: str = "×"
    code_numpy: str = ""
    code_pytorch: str = ""


class BinaryElementwiseOperator(BaseOperator):
    def __init__(self, cfg: BinaryOpConfig):
        self.cfg = cfg

    def _op_symbol(self, attrs: dict[str, Any] | None = None) -> str:
        if self.cfg.op_type == "BitShift" and str((attrs or {}).get("direction", "LEFT")).upper() == "RIGHT":
            return ">>"
        return self.cfg.symbol

    def metadata(self) -> OperatorMetadata:
        presets = [
            PresetInfo(id="same_shape", name_zh="同形状逐元素运算 [2,3]", description_zh="两个张量形状完全相同，逐格一一对应。"),
        ]
        if self.cfg.broadcast_b is not None:
            presets.append(PresetInfo(id="broadcast", name_zh=f"广播运算 [2,3] {self.cfg.symbol} [1,3]", description_zh="右操作数长度为 1 的维度沿行方向自动广播。"))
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
            presets=presets,
            supports_bias=False,
            view_hints={"primary_view": "binary_broadcast", "supports_bidirectional_trace": True},
        )

    def default_inputs(self, preset_id: str | None = None) -> tuple[list[TensorData], dict[str, Any], int]:
        dt = self.cfg.default_dtype
        np_dt = np_dtype_of(dt)
        a_arr = np.array(self.cfg.default_a, dtype=np_dt)
        if preset_id == "broadcast" and self.cfg.broadcast_b is not None:
            b_arr = np.array(self.cfg.broadcast_b, dtype=np_dt)
        else:
            b_arr = np.array(self.cfg.default_b, dtype=np_dt)
        na, nb = self.cfg.input_names
        return (
            [
                ndarray_to_tensor_data(na, a_arr, dt, "input", f"左输入 {na}"),
                ndarray_to_tensor_data(nb, b_arr, dt, "input", f"右输入 {nb}"),
            ],
            dict(self.cfg.default_attrs),
            self.cfg.default_opset,
        )

    def validate(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ValidationResult:
        errors: list[FieldError] = []
        if len(inputs) < 2:
            return ValidationResult(valid=False, errors=[FieldError(field="inputs", message_zh=f"{self.cfg.op_type} 需要 2 个输入。")])
        a, b = inputs[0], inputs[1]
        if a.dtype != b.dtype:
            errors.append(FieldError(field=f"inputs.{b.name}.dtype", message_zh=f"两个输入数据类型必须一致：{a.name}={a.dtype}, {b.name}={b.dtype}。"))
        if self.cfg.allowed_dtypes == "bool" and a.dtype != "BOOL":
            errors.append(FieldError(field=f"inputs.{a.name}.dtype", message_zh=f"{self.cfg.op_type} 仅支持 BOOL 类型。"))
        elif self.cfg.allowed_dtypes == "int" and not is_int_dtype(a.dtype):
            errors.append(FieldError(field=f"inputs.{a.name}.dtype", message_zh=f"{self.cfg.op_type} 仅支持整数类型。"))
        elif self.cfg.allowed_dtypes == "uint" and a.dtype not in ("UINT8", "UINT16", "UINT32", "UINT64"):
            errors.append(FieldError(field=f"inputs.{a.name}.dtype", message_zh=f"{self.cfg.op_type} 要求无符号整数类型 (UINT8/UINT16/UINT32/UINT64)。"))
        elif self.cfg.allowed_dtypes == "numeric" and a.dtype == "BOOL":
            errors.append(FieldError(field=f"inputs.{a.name}.dtype", message_zh=f"{self.cfg.op_type} 不支持 BOOL 输入。"))

        _, b_err = broadcast_shapes(a.shape, b.shape)
        if b_err:
            errors.append(FieldError(field=f"inputs.{b.name}.shape", message_zh=b_err, suggestion_zh="请保证从右向左对应维度相等或其中一方为 1。"))

        if not errors and self.cfg.extra_check_fn is not None:
            msg = self.cfg.extra_check_fn(tensor_data_to_ndarray(a), tensor_data_to_ndarray(b), attrs)
            if msg:
                errors.append(FieldError(field=f"inputs.{b.name}", message_zh=msg))

        return ValidationResult(valid=len(errors) == 0, errors=errors)

    def infer_shape(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> dict[str, Any]:
        out_shape, _ = broadcast_shapes(inputs[0].shape, inputs[1].shape)
        assert out_shape is not None
        return {"output_shapes": [out_shape], "derivation_zh": f"{inputs[0].shape} {self._op_symbol(attrs)} {inputs[1].shape} 广播 → {out_shape}。"}

    def compute(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> list[TensorData]:
        a_arr = tensor_data_to_ndarray(inputs[0])
        b_arr = tensor_data_to_ndarray(inputs[1])
        out = self.cfg.compute_fn(a_arr, b_arr, attrs)
        out_dt = self.cfg.out_dtype_override or inputs[0].dtype
        return [ndarray_to_tensor_data("C", out, out_dt, "output", f"{self.cfg.zh_name}输出")]

    def generate_steps(
        self,
        inputs: list[TensorData],
        outputs: list[TensorData],
        attrs: dict[str, Any],
        opset: int,
    ) -> tuple[list[AnimationStep], TraceMap, bool, str, dict[str, Any]]:
        a_td, b_td, c_td = inputs[0], inputs[1], outputs[0]
        a_arr = tensor_data_to_ndarray(a_td)
        b_arr = tensor_data_to_ndarray(b_td)
        c_arr = tensor_data_to_ndarray(c_td)
        na, nb = a_td.name, b_td.name
        total = c_td.size
        steps: list[AnimationStep] = []
        trace_entries: dict[str, TraceEntry] = {}
        a_targets: dict[str, list[TraceRef]] = {}
        b_targets: dict[str, list[TraceRef]] = {}
        truncated = False
        trunc_note = ""

        for lin in range(total):
            oc = coords_from_linear(lin, c_td.shape)
            ac = map_broadcast_coords(oc, a_td.shape)
            bc = map_broadcast_coords(oc, b_td.shape)
            av = clean_scalar(a_arr[tuple(ac)] if ac else a_arr.item(), a_td.dtype)
            bv = clean_scalar(b_arr[tuple(bc)] if bc else b_arr.item(), b_td.dtype)
            cv = clean_scalar(c_arr[tuple(oc)] if oc else c_arr.item(), c_td.dtype)
            a_lin = compute_linear_index(ac, a_td.shape)
            b_lin = compute_linear_index(bc, b_td.shape)

            is_bc_a = ac != oc
            is_bc_b = bc != oc
            ck = trace_key("C", oc)
            trace_entries[ck] = TraceEntry(
                key=ck, tensor_id="C", coords=oc, linear_index=lin, value=cv,
                sources=[
                    TraceRef(tensor_id=na, coords=ac, linear_index=a_lin, value=av, role="input", note_zh="广播读取" if is_bc_a else "对应读取"),
                    TraceRef(tensor_id=nb, coords=bc, linear_index=b_lin, value=bv, role="input", note_zh="广播读取" if is_bc_b else "对应读取"),
                ],
                formula_zh=f"C{oc} = {self.cfg.op_type}({na}{ac}={av}, {nb}{bc}={bv}) = {cv}",
            )
            a_targets.setdefault(trace_key(na, ac), []).append(TraceRef(tensor_id="C", coords=oc, linear_index=lin, value=cv, role="output"))
            b_targets.setdefault(trace_key(nb, bc), []).append(TraceRef(tensor_id="C", coords=oc, linear_index=lin, value=cv, role="output"))

            if len(steps) < MAX_ANIMATION_STEPS:
                gid = f"g{lin % 4}"
                badge = f"#{lin + 1}"
                steps.append(
                    AnimationStep(
                        index=lin,
                        title_zh=f"输出坐标 {oc}: {na}{ac}({av}) {self._op_symbol(attrs)} {nb}{bc}({bv}) = {cv}",
                        description_zh=(
                            f"读取 {na}{ac}={av}" + ("（广播）" if is_bc_a else "")
                            + f" 与 {nb}{bc}={bv}" + ("（广播）" if is_bc_b else "")
                            + f"，写入 C{oc}={cv}。"
                        ),
                        formula_latex=self.cfg.step_latex_fn(av, bv, attrs, cv),
                        highlights=[
                            StepHighlight(tensor_id=na, coords=ac, linear_index=a_lin, role="input", group_id=gid, label="广播" if is_bc_a else badge, value=av),
                            StepHighlight(tensor_id=nb, coords=bc, linear_index=b_lin, role="input", group_id=gid, label="广播" if is_bc_b else badge, value=bv),
                            StepHighlight(tensor_id="C", coords=oc, linear_index=lin, role="output", group_id=gid, label=badge, value=cv),
                        ],
                        writes=[StepWrite(tensor_id="C", coords=oc, linear_index=lin, value=cv, mode="set", group_id=gid, label=badge)],
                    )
                )
            else:
                truncated = True

        for ak, refs in a_targets.items():
            coords = [int(x) for x in ak.split(":")[1].split(",") if x != ""]
            v = clean_scalar(a_arr[tuple(coords)] if coords else a_arr.item(), a_td.dtype)
            trace_entries[ak] = TraceEntry(key=ak, tensor_id=na, coords=coords, linear_index=compute_linear_index(coords, a_td.shape), value=v, targets=refs, formula_zh=f"{na}{coords}={v} 参与了 {len(refs)} 个输出计算。")
        for bk, refs in b_targets.items():
            coords = [int(x) for x in bk.split(":")[1].split(",") if x != ""]
            v = clean_scalar(b_arr[tuple(coords)] if coords else b_arr.item(), b_td.dtype)
            trace_entries[bk] = TraceEntry(key=bk, tensor_id=nb, coords=coords, linear_index=compute_linear_index(coords, b_td.shape), value=v, targets=refs, formula_zh=f"{nb}{coords}={v} 参与了 {len(refs)} 个输出计算。")

        if truncated:
            trunc_note = f"元素总数 {total} 超过 {MAX_ANIMATION_STEPS}，已截取前 {MAX_ANIMATION_STEPS} 步。"

        return steps, TraceMap(entries=trace_entries), truncated, trunc_note, {"total_steps_estimated": total}

    def explain(self, inputs: list[TensorData], outputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ExplainPayload:
        a, b, c = inputs[0], inputs[1], outputs[0]
        return ExplainPayload(
            principle_zh=self.cfg.principle_zh + "\n支持 NumPy 风格多向广播（维度从右向左对齐，长度相等或其中之一为 1）。",
            formulas_latex=[self.cfg.formula_latex],
            shape_derivation_zh=f"{a.name} {a.shape} {self._op_symbol(attrs)} {b.name} {b.shape} → {c.shape}",
            dtype_rules_zh=f"输入类型 {a.dtype} → 输出类型 {c.dtype}。",
            param_stats=ParamStats(input_elements=a.size + b.size, output_elements=c.size, trainable_params=0, estimated_macs=c.size),
            code_numpy=self.cfg.code_numpy or "# NumPy broadcast elementwise",
            code_pytorch=self.cfg.code_pytorch or "# PyTorch broadcast elementwise",
            code_cpp=f"// broadcast {self.cfg.op_type}",
            onnx_doc_url=f"https://onnx.ai/onnx/operators/onnx__{self.cfg.op_type}.html",
            deployment_notes_zh="端侧部署提示：广播维度的 Add/Mul（如残差连接、通道偏置/缩放）在 NPU 上通常能与前级 Conv 融合；非连续多维广播可能触发额外复制。",
        )

    def adapt_from_node(self, node_detail: NodeDetailDTO) -> TeachingAdaptationDTO:
        attrs = dict(self.cfg.default_attrs)
        for a in node_detail.attributes:
            if a.name in attrs and a.value is not None:
                attrs[a.name] = a.value
        sa = node_detail.inputs[0].shape if len(node_detail.inputs) >= 1 else []
        sb = node_detail.inputs[1].shape if len(node_detail.inputs) >= 2 else []
        preset = "broadcast" if (sa != sb and self.cfg.broadcast_b is not None) else "same_shape"
        def_in, _, _ = self.default_inputs(preset)
        sim = self.simulate(inputs=def_in, attrs=attrs, opset=node_detail.opset)
        sym = self._op_symbol(attrs)
        subs = [TeachingSubstitution(item="输入形状", original=f"{sa} {sym} {sb}", adapted=f"{def_in[0].shape} {sym} {def_in[1].shape}", reason_zh=f"保留 {self.cfg.op_type} 广播与逐元素语义，缩为可演示矩阵。")]
        return TeachingAdaptationDTO(can_teach=True, can_preserve_semantics=True, reason_zh=f"已适配 {self.cfg.op_type} 教学实例。", downscaled=True, substitutions=subs, simulation=sim)


def _chk_div_nonzero(_: np.ndarray, b: np.ndarray, __: dict) -> str | None:
    if np.any(b == 0):
        return "右操作数 B 包含 0：整数除法或教学演示不允许除以 0。"
    return None


_BINARY_CONFIGS: list[BinaryOpConfig] = [
    BinaryOpConfig(
        op_type="Add", zh_name="逐元素加法", aliases=["add", "加法", "残差相加"], categories=["基础数学"],
        summary_zh="执行支持多向广播的逐元素加法 A + B。",
        principle_zh="对两个张量对应坐标相加，常用于 ResNet 残差连接和特征融合。",
        formula_latex=r"C[i] = A[i] + B[i]",
        step_latex_fn=lambda a, b, _, c: rf"{a} + {b} = {c}",
        compute_fn=lambda a, b, _: a + b,
        default_a=[[1, 2, 3], [4, 5, 6]], default_b=[[10, 20, 30], [40, 50, 60]], broadcast_b=[[10, 20, 30]],
        symbol="+", code_numpy="c = a + b", code_pytorch="c = torch.add(a, b)",
    ),
    BinaryOpConfig(
        op_type="Sub", zh_name="逐元素减法", aliases=["sub", "减法", "差值"], categories=["基础数学"],
        summary_zh="执行支持多向广播的逐元素减法 A - B。",
        principle_zh="对两个张量对应位置求差 A - B。",
        formula_latex=r"C[i] = A[i] - B[i]",
        step_latex_fn=lambda a, b, _, c: rf"{a} - {b} = {c}",
        compute_fn=lambda a, b, _: a - b,
        default_a=[[10, 8, 6], [4, 2, 0]], default_b=[[1, 2, 3], [4, 5, 6]], broadcast_b=[[1, 2, 3]],
        symbol="-", code_numpy="c = a - b", code_pytorch="c = torch.sub(a, b)",
    ),
    BinaryOpConfig(
        op_type="Mul", zh_name="逐元素乘法", aliases=["mul", "乘法", "缩放"], categories=["基础数学"],
        summary_zh="执行支持多向广播的逐元素乘法 A × B（Hadamard 积）。",
        principle_zh="对应元素相乘，常用于通道注意力加权和尺度缩放。",
        formula_latex=r"C[i] = A[i] \times B[i]",
        step_latex_fn=lambda a, b, _, c: rf"{a} \times {b} = {c}",
        compute_fn=lambda a, b, _: a * b,
        default_a=[[1, 2, 3], [4, 5, 6]], default_b=[[2, -1, 0.5], [1, 0, -2]], broadcast_b=[[2, 0.5, -1]],
        symbol="×", code_numpy="c = a * b", code_pytorch="c = torch.mul(a, b)",
    ),
    BinaryOpConfig(
        op_type="Div", zh_name="逐元素除法", aliases=["div", "除法"], categories=["基础数学"],
        summary_zh="执行支持多向广播的逐元素除法 A / B。",
        principle_zh="浮点输入做真除法，整数输入做向零截断整数除法。",
        formula_latex=r"C[i] = \frac{A[i]}{B[i]}",
        step_latex_fn=lambda a, b, _, c: rf"\frac{{{a}}}{{{b}}} \approx {c}",
        compute_fn=lambda a, b, _: (np.trunc(a / b).astype(a.dtype) if np.issubdtype(a.dtype, np.integer) else (a / b).astype(a.dtype)),
        default_a=[[6, 8, 9], [10, 12, 15]], default_b=[[2, 4, 3], [5, 3, 5]], broadcast_b=[[2, 4, 3]],
        extra_check_fn=_chk_div_nonzero, symbol="÷",
        code_numpy="c = a / b", code_pytorch="c = torch.div(a, b)",
    ),
    BinaryOpConfig(
        op_type="Pow", zh_name="幂运算", aliases=["pow", "乘方", "幂"], categories=["基础数学"],
        summary_zh="逐元素计算幂运算 A ^ B（支持广播）。",
        principle_zh="以 A 为底、B 为指数计算幂函数。",
        formula_latex=r"C[i] = A[i]^{B[i]}",
        step_latex_fn=lambda a, b, _, c: rf"{a}^{{{b}}} \approx {c}",
        compute_fn=lambda a, b, _: np.power(a, b).astype(a.dtype),
        default_a=[[2, 3, 4], [1, 2, 5]], default_b=[[2, 2, 0.5], [3, -1, 2]], broadcast_b=[[2, 2, 0.5]],
        symbol="^", code_numpy="c = np.power(a, b)", code_pytorch="c = torch.pow(a, b)",
    ),
    BinaryOpConfig(
        op_type="Mod", zh_name="取模运算", aliases=["mod", "取余", "fmod"], categories=["基础数学"],
        summary_zh="逐元素求余数，支持 Python 向下取整模 (fmod=0) 与 C 截断模 (fmod=1)。",
        principle_zh="浮点型输入按 ONNX 规范需设置 fmod=1；整数型默认 fmod=0。",
        formula_latex=r"C[i] = A[i] \bmod B[i]",
        step_latex_fn=lambda a, b, attr, c: rf"{a} \bmod {b} = {c}",
        compute_fn=lambda a, b, attr: (np.fmod(a, b) if int(attr.get("fmod", 0)) == 1 else np.mod(a, b)).astype(a.dtype),
        default_a=[[7, -7, 10], [8, 9, -5]], default_b=[[3, 3, 4], [5, 2, 3]], broadcast_b=[[3, 3, 4]],
        default_dtype="INT32",
        attr_schemas=[AttrSchema(name="fmod", type="int", default=0, options=[0, 1], description_zh="0=符号随除数；1=C fmod（浮点必须设为 1）。")],
        default_attrs={"fmod": 0}, extra_check_fn=_chk_div_nonzero, symbol="%",
        code_numpy="c = np.fmod(a, b) if fmod else np.mod(a, b)", code_pytorch="c = torch.fmod(a, b)",
    ),
    BinaryOpConfig(
        op_type="Equal", zh_name="相等比较", aliases=["equal", "=="], categories=["比较与逻辑"],
        summary_zh="逐元素判断 A == B，返回布尔张量。",
        principle_zh="支持广播的等值比较。",
        formula_latex=r"C[i] = (A[i] == B[i])",
        step_latex_fn=lambda a, b, _, c: rf"({a} == {b}) \to {c}",
        compute_fn=lambda a, b, _: np.equal(a, b),
        default_a=[[1, 2, 3], [4, 5, 6]], default_b=[[1, 0, 3], [4, 2, 6]], broadcast_b=[[1, 5, 3]],
        out_dtype_override="BOOL", allowed_dtypes="any", symbol="==",
        code_numpy="c = (a == b)", code_pytorch="c = torch.eq(a, b)",
    ),
    BinaryOpConfig(
        op_type="Greater", zh_name="大于比较", aliases=["greater", ">"], categories=["比较与逻辑"],
        summary_zh="逐元素判断 A > B，返回布尔张量。",
        principle_zh="支持广播的大于比较。",
        formula_latex=r"C[i] = (A[i] > B[i])",
        step_latex_fn=lambda a, b, _, c: rf"({a} > {b}) \to {c}",
        compute_fn=lambda a, b, _: np.greater(a, b),
        default_a=[[1, 5, 3], [4, 2, 8]], default_b=[[2, 3, 3], [1, 4, 6]], broadcast_b=[[2, 3, 5]],
        out_dtype_override="BOOL", symbol=">",
        code_numpy="c = (a > b)", code_pytorch="c = torch.gt(a, b)",
    ),
    BinaryOpConfig(
        op_type="GreaterOrEqual", zh_name="大于等于比较", aliases=["greaterorequal", ">="], categories=["比较与逻辑"],
        summary_zh="逐元素判断 A >= B，返回布尔张量。",
        principle_zh="支持广播的大于等于比较。",
        formula_latex=r"C[i] = (A[i] \ge B[i])",
        step_latex_fn=lambda a, b, _, c: rf"({a} \ge {b}) \to {c}",
        compute_fn=lambda a, b, _: np.greater_equal(a, b),
        default_a=[[1, 5, 3], [4, 2, 8]], default_b=[[2, 3, 3], [1, 4, 6]], broadcast_b=[[2, 3, 5]],
        out_dtype_override="BOOL", default_opset=16, symbol="≥",
        code_numpy="c = (a >= b)", code_pytorch="c = torch.ge(a, b)",
    ),
    BinaryOpConfig(
        op_type="Less", zh_name="小于比较", aliases=["less", "<"], categories=["比较与逻辑"],
        summary_zh="逐元素判断 A < B，返回布尔张量。",
        principle_zh="支持广播的小于比较。",
        formula_latex=r"C[i] = (A[i] < B[i])",
        step_latex_fn=lambda a, b, _, c: rf"({a} < {b}) \to {c}",
        compute_fn=lambda a, b, _: np.less(a, b),
        default_a=[[1, 5, 3], [4, 2, 8]], default_b=[[2, 3, 3], [1, 4, 6]], broadcast_b=[[2, 3, 5]],
        out_dtype_override="BOOL", symbol="<",
        code_numpy="c = (a < b)", code_pytorch="c = torch.lt(a, b)",
    ),
    BinaryOpConfig(
        op_type="LessOrEqual", zh_name="小于等于比较", aliases=["lessorequal", "<="], categories=["比较与逻辑"],
        summary_zh="逐元素判断 A <= B，返回布尔张量。",
        principle_zh="支持广播的小于等于比较。",
        formula_latex=r"C[i] = (A[i] \le B[i])",
        step_latex_fn=lambda a, b, _, c: rf"({a} \le {b}) \to {c}",
        compute_fn=lambda a, b, _: np.less_equal(a, b),
        default_a=[[1, 5, 3], [4, 2, 8]], default_b=[[2, 3, 3], [1, 4, 6]], broadcast_b=[[2, 3, 5]],
        out_dtype_override="BOOL", default_opset=16, symbol="≤",
        code_numpy="c = (a <= b)", code_pytorch="c = torch.le(a, b)",
    ),
    BinaryOpConfig(
        op_type="And", zh_name="逻辑与", aliases=["and", "逻辑与"], categories=["比较与逻辑"],
        summary_zh="对两个布尔张量逐元素执行逻辑与（支持广播）。",
        principle_zh="仅当 A 和 B 同为 True 时输出 True。",
        formula_latex=r"C[i] = A[i] \land B[i]",
        step_latex_fn=lambda a, b, _, c: rf"({a} \land {b}) = {c}",
        compute_fn=lambda a, b, _: np.logical_and(a, b),
        default_a=[[True, True, False], [False, True, False]], default_b=[[True, False, True], [False, True, True]], broadcast_b=[[True, False, True]],
        default_dtype="BOOL", allowed_dtypes="bool", symbol="∧",
        code_numpy="c = np.logical_and(a, b)", code_pytorch="c = torch.logical_and(a, b)",
    ),
    BinaryOpConfig(
        op_type="Or", zh_name="逻辑或", aliases=["or", "逻辑或"], categories=["比较与逻辑"],
        summary_zh="对两个布尔张量逐元素执行逻辑或（支持广播）。",
        principle_zh="A 或 B 任一为 True 即输出 True。",
        formula_latex=r"C[i] = A[i] \lor B[i]",
        step_latex_fn=lambda a, b, _, c: rf"({a} \lor {b}) = {c}",
        compute_fn=lambda a, b, _: np.logical_or(a, b),
        default_a=[[True, True, False], [False, True, False]], default_b=[[True, False, True], [False, True, True]], broadcast_b=[[True, False, True]],
        default_dtype="BOOL", allowed_dtypes="bool", symbol="∨",
        code_numpy="c = np.logical_or(a, b)", code_pytorch="c = torch.logical_or(a, b)",
    ),
    BinaryOpConfig(
        op_type="Xor", zh_name="逻辑异或", aliases=["xor", "逻辑异或"], categories=["比较与逻辑"],
        summary_zh="对两个布尔张量逐元素执行逻辑异或（支持广播）。",
        principle_zh="A 与 B 取值不相同时输出 True。",
        formula_latex=r"C[i] = A[i] \oplus B[i]",
        step_latex_fn=lambda a, b, _, c: rf"({a} \oplus {b}) = {c}",
        compute_fn=lambda a, b, _: np.logical_xor(a, b),
        default_a=[[True, True, False], [False, True, False]], default_b=[[True, False, True], [False, True, True]], broadcast_b=[[True, False, True]],
        default_dtype="BOOL", allowed_dtypes="bool", symbol="⊕",
        code_numpy="c = np.logical_xor(a, b)", code_pytorch="c = torch.logical_xor(a, b)",
    ),
    BinaryOpConfig(
        op_type="BitwiseAnd", zh_name="按位与", aliases=["bitwiseand", "按位与", "&"], categories=["比较与逻辑"],
        summary_zh="对整数张量执行按二进制位与运算。",
        principle_zh="逐比特执行 1&1=1，其余为 0，常用于掩码屏蔽。",
        formula_latex=r"C[i] = A[i] \;\&\; B[i]",
        step_latex_fn=lambda a, b, _, c: rf"{a} \;\&\; {b} = {c}",
        compute_fn=lambda a, b, _: np.bitwise_and(a, b),
        default_a=[[12, 7, 15], [5, 9, 3]], default_b=[[10, 3, 6], [1, 12, 7]], broadcast_b=[[15, 3, 1]],
        default_dtype="INT32", allowed_dtypes="int", symbol="&",
        code_numpy="c = np.bitwise_and(a, b)", code_pytorch="c = torch.bitwise_and(a, b)",
    ),
    BinaryOpConfig(
        op_type="BitwiseOr", zh_name="按位或", aliases=["bitwiseor", "按位或", "|"], categories=["比较与逻辑"],
        summary_zh="对整数张量执行按二进制位或运算。",
        principle_zh="逐比特执行只要有 1 即为 1。",
        formula_latex=r"C[i] = A[i] \mid B[i]",
        step_latex_fn=lambda a, b, _, c: rf"{a} \mid {b} = {c}",
        compute_fn=lambda a, b, _: np.bitwise_or(a, b),
        default_a=[[8, 4, 2], [1, 5, 0]], default_b=[[4, 2, 1], [8, 2, 7]], broadcast_b=[[1, 2, 4]],
        default_dtype="INT32", allowed_dtypes="int", symbol="|",
        code_numpy="c = np.bitwise_or(a, b)", code_pytorch="c = torch.bitwise_or(a, b)",
    ),
    BinaryOpConfig(
        op_type="BitwiseXor", zh_name="按位异或", aliases=["bitwisexor", "按位异或", "^"], categories=["比较与逻辑"],
        summary_zh="对整数张量执行按二进制位异或运算。",
        principle_zh="逐比特不同为 1、相同为 0。",
        formula_latex=r"C[i] = A[i] \wedge B[i]",
        step_latex_fn=lambda a, b, _, c: rf"{a} \wedge {b} = {c}",
        compute_fn=lambda a, b, _: np.bitwise_xor(a, b),
        default_a=[[12, 7, 15], [5, 9, 3]], default_b=[[10, 3, 6], [1, 12, 7]], broadcast_b=[[15, 3, 1]],
        default_dtype="INT32", allowed_dtypes="int", symbol="^",
        code_numpy="c = np.bitwise_xor(a, b)", code_pytorch="c = torch.bitwise_xor(a, b)",
    ),
    BinaryOpConfig(
        op_type="BitShift", zh_name="按位移位", aliases=["bitshift", "左移", "右移"], categories=["比较与逻辑"],
        summary_zh="对无符号整数按 direction (LEFT/RIGHT) 逐比特移位。",
        principle_zh="左移相当于乘以 2^k（截断高位），右移相当于无符号整除 2^k。",
        formula_latex=r"C[i] = A[i] \ll B[i] \text{ 或 } A[i] \gg B[i]",
        step_latex_fn=lambda a, b, attr, c: f"{a} " + (r"\ll" if str(attr.get("direction", "LEFT")).upper() == "LEFT" else r"\gg") + f" {b} = {c}",
        compute_fn=lambda a, b, attr: (np.left_shift(a, b) if str(attr.get("direction", "LEFT")).upper() == "LEFT" else np.right_shift(a, b)).astype(a.dtype),
        default_a=[[1, 2, 4], [8, 16, 32]], default_b=[[1, 2, 1], [2, 1, 2]], broadcast_b=[[1, 2, 1]],
        default_dtype="UINT8", allowed_dtypes="uint", default_opset=11,
        attr_schemas=[AttrSchema(name="direction", type="string", default="LEFT", options=["LEFT", "RIGHT"], description_zh="移位方向：LEFT 或 RIGHT。")],
        default_attrs={"direction": "LEFT"}, symbol="<<",
        code_numpy="c = np.left_shift(a, b)", code_pytorch="c = torch.bitwise_left_shift(a, b)",
    ),
    BinaryOpConfig(
        op_type="PRelu", zh_name="参数化 ReLU", aliases=["prelu", "可学习斜率"], categories=["激活"],
        summary_zh="负半轴斜率由可学习参数 slope 决定的 PReLU（支持广播）。",
        principle_zh="X >= 0 输出 X；X < 0 输出 slope * X。",
        formula_latex=r"Y[i] = \begin{cases} X[i] & X[i] \ge 0 \\ \text{slope}[i] \cdot X[i] & X[i] < 0 \end{cases}",
        step_latex_fn=lambda a, b, _, c: rf"\text{{PRelu}}({a}, \text{{slope}}={b}) = {c}",
        compute_fn=lambda a, b, _: np.where(a < 0, a * b, a).astype(a.dtype),
        default_a=[[-2.0, 0.0, 3.0], [-4.0, 1.5, -1.0]], default_b=[[0.1, 0.2, 0.3], [0.1, 0.2, 0.3]], broadcast_b=[[0.1, 0.2, 0.5]],
        input_names=("X", "slope"), default_opset=16, symbol=",",
        code_numpy="y = np.where(x < 0, slope * x, x)", code_pytorch="y = F.prelu(x, slope)",
    ),
]

for _cfg in _BINARY_CONFIGS:
    register_operator_instance(BinaryElementwiseOperator(_cfg))
