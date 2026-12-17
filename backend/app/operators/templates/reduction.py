"""Template 4: Reduction, ArgMax/ArgMin, and CumSum/CumProd animation engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable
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
from ..base import BaseOperator


@dataclass
class ReduceConfig:
    op_type: str
    zh_name: str
    aliases: list[str]
    summary_zh: str
    formula_latex: str
    reduce_fn: Callable[[np.ndarray], float | int]
    step_op_desc: str
    default_opset: int = 18
    default_vals: list[list[float]] | None = None
    requires_positive: bool = False


class ReduceTemplateOperator(BaseOperator):
    def __init__(self, cfg: ReduceConfig):
        self.cfg = cfg

    def metadata(self) -> OperatorMetadata:
        return OperatorMetadata(
            op_type=self.cfg.op_type,
            zh_name=self.cfg.zh_name,
            aliases=self.cfg.aliases,
            categories=["归约"],
            summary_zh=self.cfg.summary_zh,
            support_status="demo",
            default_opset=self.cfg.default_opset,
            min_opset=1,
            attr_schemas=[
                AttrSchema(name="keepdims", type="int", default=1, options=[0, 1], description_zh="是否保留长度为 1 的被归约维度（1 保留，0 压缩）。"),
                AttrSchema(name="noop_with_empty_axes", type="int", default=0, options=[0, 1], description_zh="axes 为空时：0=归约所有维度；1=不做归约直接透传。"),
            ],
            presets=[
                PresetInfo(id="axis_1", name_zh="沿行归约 axis=[1] (3×4 → 3×1)", description_zh="每行 4 个元素聚合为 1 个结果。"),
                PresetInfo(id="axis_0", name_zh="沿列归约 axis=[0] (3×4 → 1×4)", description_zh="每列 3 个元素聚合为 1 个结果。"),
            ],
            supports_bias=False,
            view_hints={"primary_view": "reduction_fiber", "supports_bidirectional_trace": True},
        )

    def default_inputs(self, preset_id: str | None = None) -> tuple[list[TensorData], dict[str, Any], int]:
        vals = self.cfg.default_vals or [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, -2.0, 1.0], [0.0, 3.0, 4.0, -1.0]]
        data = np.array(vals, dtype=np.float32)
        ax = np.array([0] if preset_id == "axis_0" else [1], dtype=np.int64)
        return (
            [
                ndarray_to_tensor_data("data", data, "FLOAT", "input", "待归约输入张量"),
                ndarray_to_tensor_data("axes", ax, "INT64", "input", "归约轴列表（Opset 18+ 为可选输入）"),
            ],
            {"keepdims": 1, "noop_with_empty_axes": 0},
            self.cfg.default_opset,
        )

    def _get_axes(self, inputs: list[TensorData], attrs: dict[str, Any]) -> tuple[list[int], str | None]:
        rank = len(inputs[0].shape)
        if len(inputs) >= 2 and inputs[1] is not None and len(inputs[1].flat) > 0:
            raw_axes = [int(a) for a in inputs[1].flat]
        elif "axes" in attrs and attrs["axes"]:
            raw_axes = [int(a) for a in attrs["axes"]]
        else:
            raw_axes = []

        norm: list[int] = []
        for a in raw_axes:
            na = a + rank if a < 0 else a
            if na < 0 or na >= rank:
                return [], f"归约轴 axis={a} 超出输入维度范围 [-{rank}, {rank - 1}]。"
            if na in norm:
                return [], f"归约轴列表存在重复轴 {a}。"
            norm.append(na)
        return norm, None

    def validate(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ValidationResult:
        errors: list[FieldError] = []
        if not inputs:
            return ValidationResult(valid=False, errors=[FieldError(field="inputs.data", message_zh="缺少输入张量 data。")])
        if inputs[0].dtype == "BOOL":
            errors.append(FieldError(field="inputs.data.dtype", message_zh=f"{self.cfg.op_type} 不支持 BOOL 输入。"))
        _, err = self._get_axes(inputs, attrs)
        if err:
            errors.append(FieldError(field="inputs.axes", message_zh=err))
        if not errors and self.cfg.requires_positive:
            arr = tensor_data_to_ndarray(inputs[0])
            if self.cfg.op_type == "ReduceLogSum" and np.sum(arr) <= 0:
                errors.append(FieldError(field="inputs.data", message_zh="ReduceLogSum 要求沿归约轴求和 > 0（以计算自然对数）。"))
        return ValidationResult(valid=len(errors) == 0, errors=errors)

    def infer_shape(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> dict[str, Any]:
        s = inputs[0].shape
        axes, _ = self._get_axes(inputs, attrs)
        keepdims = int(attrs.get("keepdims", 1))
        noop = int(attrs.get("noop_with_empty_axes", 0))
        if not axes:
            if noop == 1:
                out_s = list(s)
            else:
                out_s = [1] * len(s) if keepdims else []
        else:
            ax_set = set(axes)
            out_s = []
            for i, d in enumerate(s):
                if i in ax_set:
                    if keepdims:
                        out_s.append(1)
                else:
                    out_s.append(d)
        return {"output_shapes": [out_s], "derivation_zh": f"data {s} 沿 axes={axes} (keepdims={keepdims}) → {out_s}。"}

    def compute(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> list[TensorData]:
        arr = tensor_data_to_ndarray(inputs[0]).astype(np.float64)
        axes, _ = self._get_axes(inputs, attrs)
        keepdims = bool(int(attrs.get("keepdims", 1)))
        noop = int(attrs.get("noop_with_empty_axes", 0))
        if not axes:
            if noop == 1:
                return [ndarray_to_tensor_data("reduced", tensor_data_to_ndarray(inputs[0]), inputs[0].dtype, "output", "透传输出")]
            axes = list(range(arr.ndim))

        out_s = self.infer_shape(inputs, attrs, opset)["output_shapes"][0]
        out_arr = np.zeros(out_s, dtype=np.float64)
        ax_set = set(axes)

        for out_c in np.ndindex(*out_s) if out_s else [()]:
            # Construct slice index for arr
            slc: list[Any] = []
            out_ptr = 0
            for dim_i in range(arr.ndim):
                if dim_i in ax_set:
                    slc.append(slice(None))
                    if keepdims:
                        out_ptr += 1
                else:
                    slc.append(out_c[out_ptr])
                    out_ptr += 1
            fiber = arr[tuple(slc)]
            val = self.cfg.reduce_fn(fiber)
            if out_s:
                out_arr[out_c] = val
            else:
                out_arr = np.array(val, dtype=np.float64)

        return [ndarray_to_tensor_data("reduced", out_arr, inputs[0].dtype, "output", f"{self.cfg.zh_name}输出")]

    def generate_steps(
        self,
        inputs: list[TensorData],
        outputs: list[TensorData],
        attrs: dict[str, Any],
        opset: int,
    ) -> tuple[list[AnimationStep], TraceMap, bool, str, dict[str, Any]]:
        in_td, out_td = inputs[0], outputs[0]
        in_arr = tensor_data_to_ndarray(in_td)
        out_arr = tensor_data_to_ndarray(out_td)
        axes, _ = self._get_axes(inputs, attrs)
        keepdims = bool(int(attrs.get("keepdims", 1)))
        noop = int(attrs.get("noop_with_empty_axes", 0))
        if not axes:
            axes = [] if noop == 1 else list(range(in_arr.ndim))
        ax_set = set(axes)

        total = out_td.size
        steps: list[AnimationStep] = []
        trace_entries: dict[str, TraceEntry] = {}
        in_targets: dict[str, list[TraceRef]] = {}
        truncated = False
        trunc_note = ""

        for lin in range(total):
            oc = coords_from_linear(lin, out_td.shape)
            ov = clean_scalar(out_arr[tuple(oc)] if oc else out_arr.item(), out_td.dtype)
            gid = f"g{lin % 4}"
            badge = f"#{lin + 1}"

            # Enumerate all input coordinates belonging to this reduction fiber
            dim_ranges: list[list[int]] = []
            out_ptr = 0
            for dim_i in range(in_arr.ndim):
                if dim_i in ax_set:
                    dim_ranges.append(list(range(in_td.shape[dim_i])))
                    if keepdims:
                        out_ptr += 1
                else:
                    dim_ranges.append([oc[out_ptr]])
                    out_ptr += 1

            # Cartesian product of fiber coords
            fiber_coords: list[list[int]] = [[]]
            for r in dim_ranges:
                fiber_coords = [fc + [v] for fc in fiber_coords for v in r]

            hl: list[StepHighlight] = []
            sources: list[TraceRef] = []
            partials: list[PartialCalcItem] = []
            acc_vals: list[float] = []

            for f_idx, ic in enumerate(fiber_coords):
                iv = clean_scalar(in_arr[tuple(ic)], in_td.dtype)
                ilin = compute_linear_index(ic, in_td.shape)
                acc_vals.append(float(iv))
                hl.append(StepHighlight(tensor_id="data", coords=ic, linear_index=ilin, role="input", group_id=gid, label=badge, value=iv))
                sources.append(TraceRef(tensor_id="data", coords=ic, linear_index=ilin, value=iv, role="input", note_zh="归约纤维元素"))
                in_targets.setdefault(trace_key("data", ic), []).append(TraceRef(tensor_id="reduced", coords=oc, linear_index=lin, value=ov, role="output"))
                partials.append(
                    PartialCalcItem(
                        label=f"data{ic}",
                        input_coords=ic,
                        input_val=iv,
                        running_sum=clean_scalar(self.cfg.reduce_fn(np.array(acc_vals, dtype=np.float64)), out_td.dtype),
                    )
                )

            ok = trace_key("reduced", oc)
            trace_entries[ok] = TraceEntry(
                key=ok, tensor_id="reduced", coords=oc, linear_index=lin, value=ov,
                sources=sources,
                formula_zh=f"reduced{oc} = {self.cfg.op_type}({[s.value for s in sources]}) = {ov}",
            )

            if len(steps) < MAX_ANIMATION_STEPS:
                hl.append(StepHighlight(tensor_id="reduced", coords=oc, linear_index=lin, role="output", group_id=gid, label=badge, value=ov))
                steps.append(
                    AnimationStep(
                        index=lin,
                        title_zh=f"归约写入 reduced{oc} = {ov}",
                        description_zh=f"沿轴 {axes} 抽取 {len(fiber_coords)} 个元素做 {self.cfg.step_op_desc}，得到 {ov}。",
                        formula_latex=rf"\text{{{self.cfg.op_type}}}({', '.join(str(s.value) for s in sources[:6])}) = {ov}",
                        highlights=hl,
                        writes=[StepWrite(tensor_id="reduced", coords=oc, linear_index=lin, value=ov, mode="set", group_id=gid, label=badge)],
                        partial_calcs=partials[:32],
                    )
                )
            else:
                truncated = True

        for ik, refs in in_targets.items():
            ic = [int(x) for x in ik.split(":")[1].split(",")]
            iv = clean_scalar(in_arr[tuple(ic)], in_td.dtype)
            trace_entries[ik] = TraceEntry(key=ik, tensor_id="data", coords=ic, linear_index=compute_linear_index(ic, in_td.shape), value=iv, targets=refs, formula_zh=f"data{ic}={iv} 归约到 reduced{refs[0].coords}={refs[0].value}")

        if truncated:
            trunc_note = f"输出元素 {total} 超过 {MAX_ANIMATION_STEPS}，已截断动画步骤。"
        return steps, TraceMap(entries=trace_entries), truncated, trunc_note, {"total_steps_estimated": total}

    def explain(self, inputs: list[TensorData], outputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ExplainPayload:
        in_td, out_td = inputs[0], outputs[0]
        return ExplainPayload(
            principle_zh=f"{self.cfg.zh_name}（{self.cfg.op_type}）沿 axes 指定的维度将张量压缩聚合；Opset 18+ 将 axes 从属性改为可选输入张量。",
            formulas_latex=[self.cfg.formula_latex],
            shape_derivation_zh=f"data {in_td.shape} → reduced {out_td.shape}",
            dtype_rules_zh=f"保持输入数据类型 {in_td.dtype}。",
            param_stats=ParamStats(input_elements=in_td.size, output_elements=out_td.size, trainable_params=0, estimated_macs=in_td.size),
            code_numpy=f"# NumPy equivalent for {self.cfg.op_type}",
            code_pytorch=f"# PyTorch equivalent for {self.cfg.op_type}",
            code_cpp=f"// reduction along axes for {self.cfg.op_type}",
            onnx_doc_url=f"https://onnx.ai/onnx/operators/onnx__{self.cfg.op_type}.html",
            deployment_notes_zh="端侧部署提示：沿非最内维的归约可能降低访存连续性；在 NPU 上 ReduceSum/ReduceMean 有时会转换为池化或 1×1 Conv 实现。",
        )

    def adapt_from_node(self, node_detail: NodeDetailDTO) -> TeachingAdaptationDTO:
        def_in, def_attrs, _ = self.default_inputs()
        for a in node_detail.attributes:
            if a.name in def_attrs and a.value is not None:
                def_attrs[a.name] = a.value
        sim = self.simulate(inputs=def_in, attrs=def_attrs, opset=node_detail.opset)
        orig = node_detail.inputs[0].shape if node_detail.inputs else []
        return TeachingAdaptationDTO(
            can_teach=True,
            can_preserve_semantics=True,
            reason_zh=f"已适配 {self.cfg.op_type} 归约演示。",
            downscaled=True,
            substitutions=[TeachingSubstitution(item="输入张量", original=str(orig), adapted=str(def_in[0].shape), reason_zh="缩为 3×4 矩阵以清晰展示每条归约纤维的逐项聚合。")],
            simulation=sim,
        )


def _logsumexp(a: np.ndarray) -> float:
    m = np.max(a)
    return float(m + np.log(np.sum(np.exp(a - m))))


_REDUCE_CONFIGS: list[ReduceConfig] = [
    ReduceConfig("ReduceSum", "归约求和", ["reducesum", "sum", "求和"], "沿指定轴对元素累加求和。", r"Y = \sum X", lambda a: float(np.sum(a)), "求和"),
    ReduceConfig("ReduceMean", "归约求均值", ["reducemean", "mean", "平均"], "沿指定轴计算算术平均值。", r"Y = \frac{1}{N}\sum X", lambda a: float(np.mean(a)), "求平均"),
    ReduceConfig("ReduceMax", "归约最大值", ["reducemax", "max", "最大值"], "沿指定轴提取最大值。", r"Y = \max(X)", lambda a: float(np.max(a)), "取最大值"),
    ReduceConfig("ReduceMin", "归约最小值", ["reducemin", "min", "最小值"], "沿指定轴提取最小值。", r"Y = \min(X)", lambda a: float(np.min(a)), "取最小值"),
    ReduceConfig("ReduceProd", "归约连乘", ["reduceprod", "prod", "连乘"], "沿指定轴对所有元素求乘积。", r"Y = \prod X", lambda a: float(np.prod(a)), "连乘", default_vals=[[1.0, 2.0, 3.0, 1.0], [2.0, 0.5, 4.0, 1.0], [3.0, 1.0, 2.0, -1.0]]),
    ReduceConfig("ReduceL1", "L1 范数归约", ["reducel1", "l1范数"], "沿指定轴求绝对值之和 Σ|x|。", r"Y = \sum |X|", lambda a: float(np.sum(np.abs(a))), "绝对值求和"),
    ReduceConfig("ReduceL2", "L2 范数归约", ["reducel2", "l2范数", "模长"], "沿指定轴求平方和的平方根 √Σx²。", r"Y = \sqrt{\sum X^2}", lambda a: float(np.sqrt(np.sum(a * a))), "平方和开方"),
    ReduceConfig("ReduceLogSum", "对数求和归约", ["reducelogsum"], "沿指定轴先求和再取自然对数 ln(Σx)。", r"Y = \ln(\sum X)", lambda a: float(np.log(np.sum(a))), "求和后取对数", default_vals=[[1.0, 2.0, 3.0, 4.0], [2.0, 1.0, 0.5, 1.5], [1.0, 3.0, 2.0, 2.0]], requires_positive=True),
    ReduceConfig("ReduceLogSumExp", "LogSumExp 归约", ["reducelogsumexp", "lse"], "数值稳定版 ln(Σe^x)，常用于 Softmax 分母。", r"Y = m + \ln(\sum e^{X - m})", _logsumexp, "指数求和再取对数"),
    ReduceConfig("ReduceSumSquare", "平方和归约", ["reducesumsquare", "平方和"], "沿指定轴计算元素平方之和 Σx²。", r"Y = \sum X^2", lambda a: float(np.sum(a * a)), "平方求和"),
]

for _rc in _REDUCE_CONFIGS:
    register_operator_instance(ReduceTemplateOperator(_rc))


# --- ArgMax / ArgMin ---
class ArgExtremumOperator(BaseOperator):
    def __init__(self, op_type: str):
        self.op_type = op_type
        self.is_max = op_type == "ArgMax"

    def metadata(self) -> OperatorMetadata:
        zh = "最大值索引" if self.is_max else "最小值索引"
        return OperatorMetadata(
            op_type=self.op_type,
            zh_name=zh,
            aliases=[self.op_type.lower(), zh],
            categories=["索引与写入", "归约"],
            summary_zh=f"沿指定 axis 返回{'最大' if self.is_max else '最小'}值所在整数下标（INT64）。",
            support_status="demo",
            default_opset=13,
            min_opset=1,
            attr_schemas=[
                AttrSchema(name="axis", type="int", default=1, description_zh="查找极值的维度轴。"),
                AttrSchema(name="keepdims", type="int", default=1, options=[0, 1], description_zh="是否保留长度为 1 的归约轴。"),
                AttrSchema(name="select_last_index", type="int", default=0, options=[0, 1], description_zh="出现相同极值时：0=返回首次出现下标，1=返回最后一次出现下标。"),
            ],
            presets=[PresetInfo(id="default", name_zh="含重复极值示例 [3,4]", description_zh="包含并列极值，可切换 select_last_index=0/1 对比下标变化。")],
            supports_bias=False,
            view_hints={"primary_view": "reduction_fiber", "supports_bidirectional_trace": True},
        )

    def default_inputs(self, preset_id: str | None = None) -> tuple[list[TensorData], dict[str, Any], int]:
        arr = np.array([[1.0, 5.0, 5.0, 2.0], [9.0, 3.0, 1.0, 9.0], [4.0, 4.0, 2.0, 0.0]], dtype=np.float32)
        return ([ndarray_to_tensor_data("data", arr, "FLOAT", "input", "输入张量")], {"axis": 1, "keepdims": 1, "select_last_index": 0}, 13)

    def validate(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ValidationResult:
        if not inputs:
            return ValidationResult(valid=False, errors=[FieldError(field="inputs.data", message_zh="缺少输入 data。")])
        rank = len(inputs[0].shape)
        if rank == 0:
            return ValidationResult(valid=False, errors=[FieldError(field="inputs.data.shape", message_zh=f"{self.op_type} 要求至少 1D 张量。")])
        ax = int(attrs.get("axis", 0))
        if ax < -rank or ax >= rank:
            return ValidationResult(valid=False, errors=[FieldError(field="attrs.axis", message_zh=f"axis={ax} 越界，合法范围为 [-{rank}, {rank - 1}]。")])
        return ValidationResult(valid=True)

    def infer_shape(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> dict[str, Any]:
        s = list(inputs[0].shape)
        ax = int(attrs.get("axis", 0))
        if ax < 0:
            ax += len(s)
        kd = int(attrs.get("keepdims", 1))
        out_s = [1 if (i == ax and kd) else d for i, d in enumerate(s) if not (i == ax and not kd)]
        return {"output_shapes": [out_s], "derivation_zh": f"沿 axis={ax} (keepdims={kd}) → 输出 INT64 形状 {out_s}。"}

    def compute(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> list[TensorData]:
        arr = tensor_data_to_ndarray(inputs[0])
        ax = int(attrs.get("axis", 0))
        if ax < 0:
            ax += arr.ndim
        kd = bool(int(attrs.get("keepdims", 1)))
        last = bool(int(attrs.get("select_last_index", 0)))
        work = np.flip(arr, axis=ax) if last else arr
        idx = np.argmax(work, axis=ax) if self.is_max else np.argmin(work, axis=ax)
        if last:
            idx = arr.shape[ax] - 1 - idx
        if kd:
            idx = np.expand_dims(idx, axis=ax)
        return [ndarray_to_tensor_data("reduced", idx.astype(np.int64), "INT64", "output", "极值下标输出")]

    def generate_steps(self, inputs: list[TensorData], outputs: list[TensorData], attrs: dict[str, Any], opset: int):
        in_td, out_td = inputs[0], outputs[0]
        in_arr = tensor_data_to_ndarray(in_td)
        out_arr = tensor_data_to_ndarray(out_td)
        ax = int(attrs.get("axis", 0))
        if ax < 0:
            ax += in_arr.ndim
        kd = bool(int(attrs.get("keepdims", 1)))
        steps: list[AnimationStep] = []
        trace_entries: dict[str, TraceEntry] = {}

        for lin in range(out_td.size):
            oc = coords_from_linear(lin, out_td.shape)
            ov = int(out_arr[tuple(oc)] if oc else out_arr.item())
            gid = f"g{lin % 4}"
            badge = f"#{lin + 1}"
            hl: list[StepHighlight] = []
            partials: list[PartialCalcItem] = []
            sources: list[TraceRef] = []

            for k in range(in_td.shape[ax]):
                ic = list(oc)
                if kd:
                    ic[ax] = k
                else:
                    ic.insert(ax, k)
                iv = clean_scalar(in_arr[tuple(ic)], in_td.dtype)
                ilin = compute_linear_index(ic, in_td.shape)
                hl.append(StepHighlight(tensor_id="data", coords=ic, linear_index=ilin, role="input", group_id="out" if k == ov else gid, label=f"idx={k}" if k == ov else str(k), value=iv))
                sources.append(TraceRef(tensor_id="data", coords=ic, linear_index=ilin, value=iv, role="input", note_zh=f"下标 {k}"))
                partials.append(PartialCalcItem(label=f"下标 {k}", input_coords=ic, input_val=iv, running_sum=ov if k == ov else None))

            ok = trace_key("reduced", oc)
            trace_entries[ok] = TraceEntry(key=ok, tensor_id="reduced", coords=oc, linear_index=lin, value=ov, sources=sources, formula_zh=f"最优下标={ov}")
            if len(steps) < MAX_ANIMATION_STEPS:
                hl.append(StepHighlight(tensor_id="reduced", coords=oc, linear_index=lin, role="output", group_id="out", label=f"={ov}", value=ov))
                steps.append(
                    AnimationStep(
                        index=lin,
                        title_zh=f"搜索极值下标 → reduced{oc} = {ov}",
                        description_zh=f"沿 axis={ax} 比较 {in_td.shape[ax]} 个候选元素，选中{'最大' if self.is_max else '最小'}值所在位置 {ov}。",
                        formula_latex=rf"Y{oc} = \text{{{self.op_type}}}_{{\text{{axis}}={ax}}}(X) = {ov}",
                        highlights=hl,
                        writes=[StepWrite(tensor_id="reduced", coords=oc, linear_index=lin, value=ov, mode="set", group_id="out", label=f"={ov}")],
                        partial_calcs=partials,
                    )
                )
        return steps, TraceMap(entries=trace_entries), False, "", {"total_steps_estimated": out_td.size}

    def explain(self, inputs: list[TensorData], outputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ExplainPayload:
        return ExplainPayload(
            principle_zh=f"{self.op_type} 沿指定轴搜索{'最大' if self.is_max else '最小'}元素并返回其 0 起始下标（INT64）。常用于分类得分解码和语义分割逐像素类别预测。",
            formulas_latex=[rf"Y = \arg\max/\min_{{\text{{axis}}}} X"],
            shape_derivation_zh=f"{inputs[0].shape} → {outputs[0].shape} (INT64)",
            dtype_rules_zh="输入可为数值型，输出固定为 INT64。",
            param_stats=ParamStats(input_elements=inputs[0].size, output_elements=outputs[0].size),
            code_numpy=f"y = np.{'argmax' if self.is_max else 'argmin'}(x, axis=axis)",
            code_pytorch=f"y = torch.{'argmax' if self.is_max else 'argmin'}(x, dim=axis, keepdim=True)",
            code_cpp=f"// scan along axis and record best index",
            onnx_doc_url=f"https://onnx.ai/onnx/operators/onnx__{self.op_type}.html",
            deployment_notes_zh="分类/分割模型尾部 ArgMax 在 RKNN 中若 keepdims=0 有时需注意后续 Reshape 对齐。",
        )


register_operator_instance(ArgExtremumOperator("ArgMax"))
register_operator_instance(ArgExtremumOperator("ArgMin"))


# --- CumSum / CumProd ---
class PrefixScanOperator(BaseOperator):
    def __init__(self, op_type: str):
        self.op_type = op_type
        self.is_sum = op_type == "CumSum"

    def metadata(self) -> OperatorMetadata:
        zh = "前缀累加" if self.is_sum else "前缀连乘"
        return OperatorMetadata(
            op_type=self.op_type,
            zh_name=zh,
            aliases=[self.op_type.lower(), zh, "cumsum" if self.is_sum else "cumprod"],
            categories=["归约", "基础数学"],
            summary_zh=f"沿指定轴计算前缀{'累加和' if self.is_sum else '累积乘积'}，支持 exclusive 与 reverse 模式。",
            support_status="demo",
            default_opset=14 if self.is_sum else 26,
            min_opset=11 if self.is_sum else 26,
            attr_schemas=[
                AttrSchema(name="exclusive", type="int", default=0, options=[0, 1], description_zh="1=不包含当前元素的排他前缀扫描。"),
                AttrSchema(name="reverse", type="int", default=0, options=[0, 1], description_zh="1=从轴末尾向开头反向扫描。"),
            ],
            presets=[PresetInfo(id="default", name_zh="沿行扫描 [2,4], axis=1", description_zh="逐格显示累积和/累积积的滚动递推过程。")],
            supports_bias=False,
            view_hints={"primary_view": "prefix_scan", "supports_bidirectional_trace": True},
        )

    def default_inputs(self, preset_id: str | None = None) -> tuple[list[TensorData], dict[str, Any], int]:
        arr = np.array([[1.0, 2.0, 3.0, 4.0], [2.0, 0.5, 4.0, 1.0]], dtype=np.float32)
        ax = np.array(1, dtype=np.int32)
        return ([ndarray_to_tensor_data("x", arr, "FLOAT", "input", "输入张量"), ndarray_to_tensor_data("axis", ax, "INT32", "input", "扫描轴标量")], {"exclusive": 0, "reverse": 0}, 14 if self.is_sum else 26)

    def validate(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ValidationResult:
        if len(inputs) < 2:
            return ValidationResult(valid=False, errors=[FieldError(field="inputs", message_zh=f"{self.op_type} 需要 x 和标量 axis 两个输入。")])
        rank = len(inputs[0].shape)
        if inputs[1].size != 1:
            return ValidationResult(valid=False, errors=[FieldError(field="inputs.axis", message_zh="axis 必须是 0D 标量。")])
        ax = int(inputs[1].flat[0])
        if ax < -rank or ax >= rank:
            return ValidationResult(valid=False, errors=[FieldError(field="inputs.axis", message_zh=f"axis={ax} 越界。")])
        return ValidationResult(valid=True)

    def infer_shape(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> dict[str, Any]:
        return {"output_shapes": [inputs[0].shape], "derivation_zh": f"前缀扫描保持形状 {inputs[0].shape} 不变。"}

    def compute(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> list[TensorData]:
        arr = tensor_data_to_ndarray(inputs[0])
        ax = int(inputs[1].flat[0])
        if ax < 0:
            ax += arr.ndim
        exclusive = bool(int(attrs.get("exclusive", 0)))
        reverse = bool(int(attrs.get("reverse", 0)))

        work = np.flip(arr, axis=ax) if reverse else arr
        res = np.cumsum(work, axis=ax) if self.is_sum else np.cumprod(work, axis=ax)
        if exclusive:
            pad_val = 0 if self.is_sum else 1
            slc_all = [slice(None)] * arr.ndim
            slc_all[ax] = slice(0, -1)
            zeros_head = np.full_like(np.take(work, [0], axis=ax), pad_val)
            res = np.concatenate([zeros_head, res[tuple(slc_all)]], axis=ax) if arr.shape[ax] > 1 else zeros_head
        if reverse:
            res = np.flip(res, axis=ax)
        return [ndarray_to_tensor_data("y", res.astype(arr.dtype), inputs[0].dtype, "output", "前缀扫描输出")]

    def generate_steps(self, inputs: list[TensorData], outputs: list[TensorData], attrs: dict[str, Any], opset: int):
        x_td, y_td = inputs[0], outputs[0]
        x_arr = tensor_data_to_ndarray(x_td)
        y_arr = tensor_data_to_ndarray(y_td)
        ax = int(inputs[1].flat[0])
        if ax < 0:
            ax += x_arr.ndim
        reverse = bool(int(attrs.get("reverse", 0)))
        exclusive = bool(int(attrs.get("exclusive", 0)))

        steps: list[AnimationStep] = []
        trace_entries: dict[str, TraceEntry] = {}
        # Walk slices in scan order
        outer_shape = [d for i, d in enumerate(x_td.shape) if i != ax]
        for outer_c in (np.ndindex(*outer_shape) if outer_shape else [()]):
            k_range = list(reversed(range(x_td.shape[ax]))) if reverse else list(range(x_td.shape[ax]))
            prefix_coords: list[list[int]] = []
            for k in k_range:
                c = list(outer_c)
                c.insert(ax, k)
                if not exclusive:
                    prefix_coords.append(c)
                yv = clean_scalar(y_arr[tuple(c)], y_td.dtype)
                ylin = compute_linear_index(c, y_td.shape)
                hl = [StepHighlight(tensor_id="x", coords=pc, linear_index=compute_linear_index(pc, x_td.shape), role="input", group_id="g0", label="参与", value=clean_scalar(x_arr[tuple(pc)], x_td.dtype)) for pc in prefix_coords]
                hl.append(StepHighlight(tensor_id="y", coords=c, linear_index=ylin, role="output", group_id="out", label="写", value=yv))
                trace_entries[trace_key("y", c)] = TraceEntry(key=trace_key("y", c), tensor_id="y", coords=c, linear_index=ylin, value=yv, sources=[TraceRef(tensor_id="x", coords=pc, linear_index=compute_linear_index(pc, x_td.shape), value=clean_scalar(x_arr[tuple(pc)], x_td.dtype), role="input") for pc in prefix_coords], formula_zh=f"y{c}={yv}")
                if len(steps) < MAX_ANIMATION_STEPS:
                    steps.append(
                        AnimationStep(
                            index=len(steps),
                            title_zh=f"扫描位置 {c} → y={yv}",
                            description_zh=f"沿 axis={ax}（exclusive={int(exclusive)}, reverse={int(reverse)}）递推写入 y{c}={yv}。",
                            formula_latex=rf"y{c} = {yv}",
                            highlights=hl,
                            writes=[StepWrite(tensor_id="y", coords=c, linear_index=ylin, value=yv, mode="set", group_id="out", label="写")],
                        )
                    )
                if exclusive:
                    prefix_coords.append(c)
        return steps, TraceMap(entries=trace_entries), False, "", {"total_steps_estimated": x_td.size}

    def explain(self, inputs: list[TensorData], outputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ExplainPayload:
        return ExplainPayload(
            principle_zh=f"{self.op_type} 沿轴对前缀序列进行{'累加' if self.is_sum else '连乘'}扫描，支持排他模式（首位置单位元）和逆向扫描。",
            formulas_latex=[rf"y_k = \sum_{{j \le k}} x_j" if self.is_sum else rf"y_k = \prod_{{j \le k}} x_j"],
            shape_derivation_zh=f"{inputs[0].shape} → {outputs[0].shape}",
            dtype_rules_zh=f"保持 {inputs[0].dtype}。",
            param_stats=ParamStats(input_elements=inputs[0].size, output_elements=outputs[0].size, estimated_macs=inputs[0].size),
            code_numpy=f"y = np.{'cumsum' if self.is_sum else 'cumprod'}(x, axis=axis)",
            code_pytorch=f"y = torch.{'cumsum' if self.is_sum else 'cumprod'}(x, dim=axis)",
            code_cpp="// prefix scan loop",
            onnx_doc_url=f"https://onnx.ai/onnx/operators/onnx__{self.op_type}.html",
            deployment_notes_zh="注意前缀扫描具有强数据依赖性，长序列通常无法完全并行，需评估端侧分块扫描开销。",
        )


register_operator_instance(PrefixScanOperator("CumSum"))
register_operator_instance(PrefixScanOperator("CumProd"))
