"""Template 5 & 6: Shape transformation, structural reordering, and tensor generation operators."""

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
    normalize_dtype,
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
from ..base import BaseOperator
from .binary_elementwise import broadcast_shapes, map_broadcast_coords


class ShapeTransformOperator(BaseOperator):
    def __init__(
        self,
        op_type: str,
        zh_name: str,
        aliases: list[str],
        categories: list[str],
        summary_zh: str,
        default_opset: int = 18,
        attr_schemas: list[AttrSchema] | None = None,
    ):
        self.op_type = op_type
        self.zh_name = zh_name
        self.aliases = aliases
        self.categories = categories
        self.summary_zh = summary_zh
        self.default_opset = default_opset
        self.attr_schemas = attr_schemas or []

    def metadata(self) -> OperatorMetadata:
        return OperatorMetadata(
            op_type=self.op_type,
            zh_name=self.zh_name,
            aliases=self.aliases,
            categories=self.categories,
            summary_zh=self.summary_zh,
            support_status="demo",
            default_opset=self.default_opset,
            min_opset=1,
            attr_schemas=self.attr_schemas,
            presets=[PresetInfo(id="default", name_zh="标准教学示例", description_zh=self.summary_zh)],
            supports_bias=False,
            view_hints={"primary_view": "shape_reorder", "supports_bidirectional_trace": True},
        )

    def default_inputs(self, preset_id: str | None = None) -> tuple[list[TensorData], dict[str, Any], int]:
        op = self.op_type
        if op == "Flatten":
            x = np.arange(1, 13, dtype=np.float32).reshape(1, 2, 2, 3)
            return [ndarray_to_tensor_data("input", x, "FLOAT", "input")], {"axis": 1}, 13
        if op == "Squeeze":
            x = np.arange(1, 7, dtype=np.float32).reshape(1, 2, 1, 3)
            axes = np.array([0, 2], dtype=np.int64)
            return [ndarray_to_tensor_data("data", x, "FLOAT", "input"), ndarray_to_tensor_data("axes", axes, "INT64", "input")], {}, 13
        if op == "Unsqueeze":
            x = np.arange(1, 7, dtype=np.float32).reshape(2, 3)
            axes = np.array([0, 2], dtype=np.int64)
            return [ndarray_to_tensor_data("data", x, "FLOAT", "input"), ndarray_to_tensor_data("axes", axes, "INT64", "input")], {}, 13
        if op == "Expand":
            x = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
            sh = np.array([3, 3], dtype=np.int64)
            return [ndarray_to_tensor_data("input", x, "FLOAT", "input"), ndarray_to_tensor_data("shape", sh, "INT64", "input")], {}, 13
        if op == "Tile":
            x = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
            rep = np.array([1, 2], dtype=np.int64)
            return [ndarray_to_tensor_data("input", x, "FLOAT", "input"), ndarray_to_tensor_data("repeats", rep, "INT64", "input")], {}, 13
        if op in ("Shape", "Size"):
            x = np.arange(1, 13, dtype=np.float32).reshape(1, 2, 2, 3)
            attrs = {"start": 0} if op == "Shape" else {}
            return [ndarray_to_tensor_data("data", x, "FLOAT", "input")], attrs, 15 if op == "Shape" else 13
        if op == "Range":
            return [
                ndarray_to_tensor_data("start", np.array(1.0, dtype=np.float32), "FLOAT", "input"),
                ndarray_to_tensor_data("limit", np.array(10.0, dtype=np.float32), "FLOAT", "input"),
                ndarray_to_tensor_data("delta", np.array(2.0, dtype=np.float32), "FLOAT", "input"),
            ], {}, 11
        if op == "Constant":
            val = np.arange(1, 7, dtype=np.float32).reshape(2, 3)
            return [ndarray_to_tensor_data("value", val, "FLOAT", "weight", "常量节点内置张量 value")], {}, 19
        if op == "ConstantOfShape":
            sh = np.array([2, 3], dtype=np.int64)
            return [ndarray_to_tensor_data("input", sh, "INT64", "input")], {"value": 3.5}, 9
        if op == "EyeLike":
            x = np.zeros((3, 4), dtype=np.float32)
            return [ndarray_to_tensor_data("input", x, "FLOAT", "input")], {"k": 0}, 9
        if op == "Trilu":
            x = np.arange(1, 10, dtype=np.float32).reshape(3, 3)
            k = np.array(0, dtype=np.int64)
            return [ndarray_to_tensor_data("input", x, "FLOAT", "input"), ndarray_to_tensor_data("k", k, "INT64", "input")], {"upper": 1}, 14
        if op == "Concat":
            x0 = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
            x1 = np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.float32)
            return [ndarray_to_tensor_data("X0", x0, "FLOAT", "input"), ndarray_to_tensor_data("X1", x1, "FLOAT", "input")], {"axis": 1}, 13
        if op == "Split":
            x = np.arange(1, 13, dtype=np.float32).reshape(2, 6)
            sp = np.array([2, 4], dtype=np.int64)
            return [ndarray_to_tensor_data("input", x, "FLOAT", "input"), ndarray_to_tensor_data("split", sp, "INT64", "input")], {"axis": 1}, 18
        if op == "Slice":
            x = np.arange(1, 17, dtype=np.float32).reshape(4, 4)
            return [
                ndarray_to_tensor_data("data", x, "FLOAT", "input"),
                ndarray_to_tensor_data("starts", np.array([1, 0], dtype=np.int64), "INT64", "input"),
                ndarray_to_tensor_data("ends", np.array([3, 3], dtype=np.int64), "INT64", "input"),
                ndarray_to_tensor_data("axes", np.array([0, 1], dtype=np.int64), "INT64", "input"),
                ndarray_to_tensor_data("steps", np.array([1, 2], dtype=np.int64), "INT64", "input"),
            ], {}, 13
        if op == "Pad":
            x = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
            pads = np.array([1, 1, 1, 1], dtype=np.int64)
            cv = np.array(0.0, dtype=np.float32)
            return [
                ndarray_to_tensor_data("data", x, "FLOAT", "input"),
                ndarray_to_tensor_data("pads", pads, "INT64", "input"),
                ndarray_to_tensor_data("constant_value", cv, "FLOAT", "input"),
            ], {"mode": "constant"}, 18
        if op == "CenterCropPad":
            x = np.arange(1, 17, dtype=np.float32).reshape(4, 4)
            sh = np.array([2, 6], dtype=np.int64)
            return [ndarray_to_tensor_data("input_data", x, "FLOAT", "input"), ndarray_to_tensor_data("shape", sh, "INT64", "input")], {}, 18
        if op == "ReverseSequence":
            x = np.arange(1, 13, dtype=np.float32).reshape(3, 4)
            seq_lens = np.array([2, 4, 1], dtype=np.int64)
            return [ndarray_to_tensor_data("input", x, "FLOAT", "input"), ndarray_to_tensor_data("sequence_lens", seq_lens, "INT64", "input")], {"batch_axis": 0, "time_axis": 1}, 10
        if op == "Compress":
            x = np.arange(1, 9, dtype=np.float32).reshape(2, 4)
            cond = np.array([True, False, True, False], dtype=np.bool_)
            return [ndarray_to_tensor_data("input", x, "FLOAT", "input"), ndarray_to_tensor_data("condition", cond, "BOOL", "input")], {"axis": 1}, 11
        if op == "OneHot":
            idx = np.array([0, 2, 1], dtype=np.int64)
            depth = np.array(4, dtype=np.int64)
            vals = np.array([0.0, 1.0], dtype=np.float32)
            return [
                ndarray_to_tensor_data("indices", idx, "INT64", "input"),
                ndarray_to_tensor_data("depth", depth, "INT64", "input"),
                ndarray_to_tensor_data("values", vals, "FLOAT", "input"),
            ], {"axis": -1}, 11
        return [], {}, self.default_opset

    def validate(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ValidationResult:
        errors: list[FieldError] = []
        op = self.op_type
        if op == "Flatten":
            rank = len(inputs[0].shape)
            ax = int(attrs.get("axis", 1))
            if ax < -rank or ax > rank:
                errors.append(FieldError(field="attrs.axis", message_zh=f"Flatten axis={ax} 必须满足 -rank <= axis <= rank (rank={rank})。"))
        elif op == "Squeeze":
            s = inputs[0].shape
            if len(inputs) >= 2 and len(inputs[1].flat) > 0:
                for raw_a in inputs[1].flat:
                    a = int(raw_a)
                    na = a + len(s) if a < 0 else a
                    if na < 0 or na >= len(s):
                        errors.append(FieldError(field="inputs.axes", message_zh=f"Squeeze axis={a} 越界。"))
                    elif s[na] != 1:
                        errors.append(FieldError(field="inputs.axes", message_zh=f"第 {na} 维长度为 {s[na]} != 1，无法被 Squeeze 压缩。"))
        elif op == "Unsqueeze":
            if len(inputs) < 2:
                errors.append(FieldError(field="inputs.axes", message_zh="Unsqueeze 需要输入 axes。"))
            else:
                out_rank = len(inputs[0].shape) + len(inputs[1].flat)
                seen = set()
                for raw_a in inputs[1].flat:
                    a = int(raw_a)
                    na = a + out_rank if a < 0 else a
                    if na < 0 or na >= out_rank:
                        errors.append(FieldError(field="inputs.axes", message_zh=f"Unsqueeze axis={a} 超出目标秩范围 [0, {out_rank - 1}]。"))
                    elif na in seen:
                        errors.append(FieldError(field="inputs.axes", message_zh=f"axes 中存在重复维度 {na}。"))
                    seen.add(na)
        elif op == "Expand":
            target_sh = [int(v) for v in inputs[1].flat]
            if any(d <= 0 for d in target_sh):
                errors.append(FieldError(field="inputs.shape", message_zh="Expand 目标 shape 必须为正整数。"))
            else:
                _, err = broadcast_shapes(inputs[0].shape, target_sh)
                if err:
                    errors.append(FieldError(field="inputs.shape", message_zh=err))
        elif op == "Tile":
            rep = [int(v) for v in inputs[1].flat]
            if len(rep) != len(inputs[0].shape):
                errors.append(FieldError(field="inputs.repeats", message_zh=f"repeats 长度 {len(rep)} 必须等于输入维度数 {len(inputs[0].shape)}。"))
            elif any(r < 0 for r in rep):
                errors.append(FieldError(field="inputs.repeats", message_zh="repeats 不能为负数。"))
        elif op == "Range":
            st, lim, dl = float(inputs[0].flat[0]), float(inputs[1].flat[0]), float(inputs[2].flat[0])
            if dl == 0:
                errors.append(FieldError(field="inputs.delta", message_zh="步长 delta 不能为 0。"))
            elif (lim - st) / dl < 0:
                errors.append(FieldError(field="inputs.delta", message_zh="delta 符号与 (limit - start) 方向相反，无法到达终点。"))
        elif op == "EyeLike":
            if len(inputs[0].shape) != 2:
                errors.append(FieldError(field="inputs.input.shape", message_zh=f"EyeLike 要求 2D 输入，当前为 {inputs[0].shape}。"))
        elif op == "Concat":
            if len(inputs) < 1:
                errors.append(FieldError(field="inputs", message_zh="Concat 至少需要 1 个输入。"))
            else:
                rank = len(inputs[0].shape)
                ax = int(attrs.get("axis", 0))
                na = ax + rank if ax < 0 else ax
                if na < 0 or na >= rank:
                    errors.append(FieldError(field="attrs.axis", message_zh=f"Concat axis={ax} 越界。"))
                else:
                    for i, t in enumerate(inputs[1:], start=1):
                        if len(t.shape) != rank or any(t.shape[d] != inputs[0].shape[d] for d in range(rank) if d != na):
                            errors.append(FieldError(field=f"inputs.{t.name}.shape", message_zh=f"输入 {t.name} {t.shape} 与 {inputs[0].name} {inputs[0].shape} 在非拼接轴上尺寸不一致。"))
        elif op == "Split":
            rank = len(inputs[0].shape)
            ax = int(attrs.get("axis", 0))
            na = ax + rank if ax < 0 else ax
            if na < 0 or na >= rank:
                errors.append(FieldError(field="attrs.axis", message_zh=f"Split axis={ax} 越界。"))
            elif len(inputs) >= 2 and sum(int(v) for v in inputs[1].flat) != inputs[0].shape[na]:
                errors.append(FieldError(field="inputs.split", message_zh=f"split 长度之和 {sum(int(v) for v in inputs[1].flat)} 必须等于输入轴长度 {inputs[0].shape[na]}。"))
        elif op == "Pad":
            rank = len(inputs[0].shape)
            pads = [int(v) for v in inputs[1].flat]
            if len(pads) != 2 * rank:
                errors.append(FieldError(field="inputs.pads", message_zh=f"pads 长度必须为 2×rank={2*rank}，当前为 {len(pads)}。"))
            elif any(p < 0 for p in pads):
                errors.append(FieldError(field="inputs.pads", message_zh="pads 不支持负填充。"))
        elif op == "OneHot":
            if int(inputs[1].flat[0]) <= 0:
                errors.append(FieldError(field="inputs.depth", message_zh="OneHot depth 必须为正整数。"))
        return ValidationResult(valid=len(errors) == 0, errors=errors)

    def _compute_numpy(self, inputs: list[TensorData], attrs: dict[str, Any]) -> tuple[list[TensorData], list[tuple[str, list[int], str, list[int], Any]]]:
        """Compute outputs AND (out_name, out_coords, src_name, src_coords, val) trace mappings."""
        op = self.op_type
        arr0 = tensor_data_to_ndarray(inputs[0]) if inputs else np.array([])
        mappings: list[tuple[str, list[int], str, list[int], Any]] = []

        if op == "Flatten":
            ax = int(attrs.get("axis", 1))
            if ax < 0:
                ax += arr0.ndim
            d0 = int(np.prod(arr0.shape[:ax])) if ax > 0 else 1
            d1 = int(np.prod(arr0.shape[ax:])) if ax < arr0.ndim else 1
            out = arr0.reshape(d0, d1)
            for lin in range(out.size):
                ic = coords_from_linear(lin, list(arr0.shape))
                oc = coords_from_linear(lin, list(out.shape))
                mappings.append(("output", oc, inputs[0].name, ic, clean_scalar(out.flat[lin], inputs[0].dtype)))
            return [ndarray_to_tensor_data("output", out, inputs[0].dtype, "output")], mappings

        if op in ("Squeeze", "Unsqueeze"):
            axes = [int(a) for a in inputs[1].flat] if len(inputs) >= 2 and len(inputs[1].flat) > 0 else None
            if op == "Squeeze":
                out = np.squeeze(arr0, axis=tuple(axes)) if axes is not None else np.squeeze(arr0)
            else:
                out = arr0.copy()
                out_rank = arr0.ndim + len(axes or [])
                norm_axes = sorted([a + out_rank if a < 0 else a for a in (axes or [])])
                for a in norm_axes:
                    out = np.expand_dims(out, axis=a)
            for lin in range(out.size):
                ic = coords_from_linear(lin, list(arr0.shape))
                oc = coords_from_linear(lin, list(out.shape))
                mappings.append(("squeezed" if op == "Squeeze" else "expanded", oc, inputs[0].name, ic, clean_scalar(out.flat[lin], inputs[0].dtype)))
            name = "squeezed" if op == "Squeeze" else "expanded"
            return [ndarray_to_tensor_data(name, out, inputs[0].dtype, "output")], mappings

        if op == "Expand":
            tsh = [int(v) for v in inputs[1].flat]
            out_sh, _ = broadcast_shapes(list(arr0.shape), tsh)
            assert out_sh is not None
            out = np.broadcast_to(arr0, out_sh).copy()
            for lin in range(out.size):
                oc = coords_from_linear(lin, list(out.shape))
                ic = map_broadcast_coords(oc, list(arr0.shape))
                mappings.append(("output", oc, inputs[0].name, ic, clean_scalar(out[tuple(oc)], inputs[0].dtype)))
            return [ndarray_to_tensor_data("output", out, inputs[0].dtype, "output")], mappings

        if op == "Tile":
            rep = [int(v) for v in inputs[1].flat]
            out = np.tile(arr0, rep)
            for lin in range(out.size):
                oc = coords_from_linear(lin, list(out.shape))
                ic = [oc[d] % arr0.shape[d] for d in range(arr0.ndim)]
                mappings.append(("output", oc, inputs[0].name, ic, clean_scalar(out[tuple(oc)], inputs[0].dtype)))
            return [ndarray_to_tensor_data("output", out, inputs[0].dtype, "output")], mappings

        if op == "Shape":
            st = int(attrs.get("start", 0))
            s = list(arr0.shape)
            if st < 0:
                st += len(s)
            end = attrs.get("end")
            if end is not None:
                en = int(end)
                if en < 0:
                    en += len(s)
                sub = s[st:en]
            else:
                sub = s[st:]
            out = np.array(sub, dtype=np.int64)
            for i, v in enumerate(sub):
                mappings.append(("shape", [i], inputs[0].name, [], int(v)))
            return [ndarray_to_tensor_data("shape", out, "INT64", "output")], mappings

        if op == "Size":
            out = np.array(arr0.size, dtype=np.int64)
            mappings.append(("size", [], inputs[0].name, [], int(arr0.size)))
            return [ndarray_to_tensor_data("size", out, "INT64", "output")], mappings

        if op == "Range":
            st, lim, dl = float(inputs[0].flat[0]), float(inputs[1].flat[0]), float(inputs[2].flat[0])
            dt = inputs[0].dtype
            out = np.arange(st, lim, dl, dtype=np_dtype_of(dt))
            for i in range(out.size):
                mappings.append(("output", [i], "start", [], clean_scalar(out[i], dt)))
            return [ndarray_to_tensor_data("output", out, dt, "output")], mappings

        if op == "Constant":
            out = arr0.copy()
            for lin in range(out.size):
                oc = coords_from_linear(lin, list(out.shape))
                mappings.append(("output", oc, "value", oc, clean_scalar(out.flat[lin], inputs[0].dtype)))
            return [ndarray_to_tensor_data("output", out, inputs[0].dtype, "output")], mappings

        if op == "ConstantOfShape":
            sh = [int(v) for v in inputs[0].flat]
            val = float(attrs.get("value", 0.0))
            out = np.full(sh, val, dtype=np.float32)
            for lin in range(out.size):
                oc = coords_from_linear(lin, sh)
                mappings.append(("output", oc, inputs[0].name, [0] if sh else [], clean_scalar(val, "FLOAT")))
            return [ndarray_to_tensor_data("output", out, "FLOAT", "output")], mappings

        if op == "EyeLike":
            k = int(attrs.get("k", 0))
            out = np.eye(arr0.shape[0], arr0.shape[1], k=k, dtype=arr0.dtype)
            for lin in range(out.size):
                oc = coords_from_linear(lin, list(out.shape))
                mappings.append(("output", oc, inputs[0].name, oc, clean_scalar(out[tuple(oc)], inputs[0].dtype)))
            return [ndarray_to_tensor_data("output", out, inputs[0].dtype, "output")], mappings

        if op == "Trilu":
            k = int(inputs[1].flat[0]) if len(inputs) >= 2 and len(inputs[1].flat) > 0 else 0
            upper = bool(int(attrs.get("upper", 1)))
            out = np.triu(arr0, k=k) if upper else np.tril(arr0, k=k)
            for lin in range(out.size):
                oc = coords_from_linear(lin, list(out.shape))
                mappings.append(("output", oc, inputs[0].name, oc, clean_scalar(out[tuple(oc)], inputs[0].dtype)))
            return [ndarray_to_tensor_data("output", out, inputs[0].dtype, "output")], mappings

        if op == "Concat":
            ax = int(attrs.get("axis", 0))
            if ax < 0:
                ax += arr0.ndim
            arrs = [tensor_data_to_ndarray(t) for t in inputs]
            out = np.concatenate(arrs, axis=ax)
            offset = 0
            for td, a in zip(inputs, arrs):
                for lin in range(a.size):
                    ic = coords_from_linear(lin, list(a.shape))
                    oc = list(ic)
                    oc[ax] += offset
                    mappings.append(("concat_result", oc, td.name, ic, clean_scalar(a[tuple(ic)], td.dtype)))
                offset += a.shape[ax]
            return [ndarray_to_tensor_data("concat_result", out, inputs[0].dtype, "output")], mappings

        if op == "Split":
            ax = int(attrs.get("axis", 0))
            if ax < 0:
                ax += arr0.ndim
            splits = [int(v) for v in inputs[1].flat] if len(inputs) >= 2 and len(inputs[1].flat) > 0 else [arr0.shape[ax] // 2, arr0.shape[ax] - arr0.shape[ax] // 2]
            indices = np.cumsum(splits)[:-1].tolist()
            chunks = np.split(arr0, indices, axis=ax)
            outs = []
            offset = 0
            for idx, ch in enumerate(chunks):
                oname = f"output_{idx}"
                outs.append(ndarray_to_tensor_data(oname, ch, inputs[0].dtype, "output"))
                for lin in range(ch.size):
                    oc = coords_from_linear(lin, list(ch.shape))
                    ic = list(oc)
                    ic[ax] += offset
                    mappings.append((oname, oc, inputs[0].name, ic, clean_scalar(ch[tuple(oc)], inputs[0].dtype)))
                offset += ch.shape[ax]
            return outs, mappings

        if op == "Slice":
            starts = [int(v) for v in inputs[1].flat]
            ends = [int(v) for v in inputs[2].flat]
            axes = [int(v) for v in inputs[3].flat] if len(inputs) >= 4 else list(range(len(starts)))
            steps_v = [int(v) for v in inputs[4].flat] if len(inputs) >= 5 else [1] * len(starts)
            slc = [slice(None)] * arr0.ndim
            idx_map: dict[int, list[int]] = {d: list(range(arr0.shape[d])) for d in range(arr0.ndim)}
            for ax, s, e, st in zip(axes, starts, ends, steps_v):
                na = ax + arr0.ndim if ax < 0 else ax
                slc[na] = slice(s, e, st)
                idx_map[na] = list(range(arr0.shape[na]))[slice(s, e, st)]
            out = arr0[tuple(slc)].copy()
            for lin in range(out.size):
                oc = coords_from_linear(lin, list(out.shape))
                ic = [idx_map[d][oc[d]] for d in range(arr0.ndim)]
                mappings.append(("output", oc, inputs[0].name, ic, clean_scalar(out[tuple(oc)], inputs[0].dtype)))
            return [ndarray_to_tensor_data("output", out, inputs[0].dtype, "output")], mappings

        if op == "Pad":
            pads = [int(v) for v in inputs[1].flat]
            rank = arr0.ndim
            pad_width = [(pads[i], pads[i + rank]) for i in range(rank)]
            mode = str(attrs.get("mode", "constant"))
            cval = float(inputs[2].flat[0]) if len(inputs) >= 3 and len(inputs[2].flat) > 0 else 0.0
            if mode == "constant":
                out = np.pad(arr0, pad_width, mode="constant", constant_values=cval)
            else:
                out = np.pad(arr0, pad_width, mode=mode)
            for lin in range(out.size):
                oc = coords_from_linear(lin, list(out.shape))
                inside = all(pad_width[d][0] <= oc[d] < pad_width[d][0] + arr0.shape[d] for d in range(rank))
                ic = [oc[d] - pad_width[d][0] for d in range(rank)] if inside else []
                mappings.append(("output", oc, inputs[0].name if inside else "constant_value", ic, clean_scalar(out[tuple(oc)], inputs[0].dtype)))
            return [ndarray_to_tensor_data("output", out, inputs[0].dtype, "output")], mappings

        if op == "CenterCropPad":
            target_sh = [int(v) for v in inputs[1].flat]
            out = arr0.copy()
            for ax, tdim in enumerate(target_sh):
                cur = out.shape[ax]
                if cur > tdim:
                    st = (cur - tdim) // 2
                    slc = [slice(None)] * out.ndim
                    slc[ax] = slice(st, st + tdim)
                    out = out[tuple(slc)]
                elif cur < tdim:
                    before = (tdim - cur) // 2
                    after = tdim - cur - before
                    pw = [(0, 0)] * out.ndim
                    pw[ax] = (before, after)
                    out = np.pad(out, pw, mode="constant")
            for lin in range(out.size):
                oc = coords_from_linear(lin, list(out.shape))
                mappings.append(("output", oc, inputs[0].name, oc if all(oc[d] < arr0.shape[d] for d in range(arr0.ndim)) else [], clean_scalar(out[tuple(oc)], inputs[0].dtype)))
            return [ndarray_to_tensor_data("output", out, inputs[0].dtype, "output")], mappings

        if op == "ReverseSequence":
            b_ax = int(attrs.get("batch_axis", 1))
            t_ax = int(attrs.get("time_axis", 0))
            seq_lens = [int(v) for v in inputs[1].flat]
            out = arr0.copy()
            for b_i, slen in enumerate(seq_lens):
                for t_i in range(slen):
                    src_c = [0] * arr0.ndim
                    dst_c = [0] * arr0.ndim
                    src_c[b_ax] = dst_c[b_ax] = b_i
                    src_c[t_ax] = slen - 1 - t_i
                    dst_c[t_ax] = t_i
                    out[tuple(dst_c)] = arr0[tuple(src_c)]
            for lin in range(out.size):
                oc = coords_from_linear(lin, list(out.shape))
                b_i = oc[b_ax]
                t_i = oc[t_ax]
                slen = seq_lens[b_i]
                ic = list(oc)
                if t_i < slen:
                    ic[t_ax] = slen - 1 - t_i
                mappings.append(("Y", oc, inputs[0].name, ic, clean_scalar(out[tuple(oc)], inputs[0].dtype)))
            return [ndarray_to_tensor_data("Y", out, inputs[0].dtype, "output")], mappings

        if op == "Compress":
            cond = tensor_data_to_ndarray(inputs[1]).astype(bool)
            ax = attrs.get("axis")
            if ax is None:
                out = np.compress(cond.reshape(-1), arr0.reshape(-1))
                true_idxs = np.flatnonzero(cond).tolist()
                for oi, si in enumerate(true_idxs):
                    if si < arr0.size:
                        mappings.append(("output", [oi], inputs[0].name, coords_from_linear(int(si), list(arr0.shape)), clean_scalar(out[oi], inputs[0].dtype)))
            else:
                na = int(ax) + arr0.ndim if int(ax) < 0 else int(ax)
                out = np.compress(cond, arr0, axis=na)
                kept = np.flatnonzero(cond).tolist()
                for lin in range(out.size):
                    oc = coords_from_linear(lin, list(out.shape))
                    ic = list(oc)
                    ic[na] = int(kept[oc[na]])
                    mappings.append(("output", oc, inputs[0].name, ic, clean_scalar(out[tuple(oc)], inputs[0].dtype)))
            return [ndarray_to_tensor_data("output", out, inputs[0].dtype, "output")], mappings

        if op == "OneHot":
            idx_arr = arr0.astype(np.int64)
            depth = int(inputs[1].flat[0])
            vals = tensor_data_to_ndarray(inputs[2])
            off_v, on_v = vals[0], vals[1]
            ax = int(attrs.get("axis", -1))
            out_rank = idx_arr.ndim + 1
            if ax < 0:
                ax += out_rank
            out_sh = list(idx_arr.shape)
            out_sh.insert(ax, depth)
            out = np.full(out_sh, off_v, dtype=vals.dtype)
            for idx_c in np.ndindex(*idx_arr.shape):
                cls_id = int(idx_arr[idx_c])
                if cls_id < 0:
                    cls_id += depth
                if 0 <= cls_id < depth:
                    oc = list(idx_c)
                    oc.insert(ax, cls_id)
                    out[tuple(oc)] = on_v
                    mappings.append(("output", oc, "indices", list(idx_c), clean_scalar(on_v, inputs[2].dtype)))
            return [ndarray_to_tensor_data("output", out, inputs[2].dtype, "output")], mappings

        return [], []

    def infer_shape(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> dict[str, Any]:
        outs, _ = self._compute_numpy(inputs, attrs)
        return {
            "output_shapes": [o.shape for o in outs],
            "derivation_zh": f"{self.op_type}: {[i.shape for i in inputs]} → {[o.shape for o in outs]}。",
        }

    def compute(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> list[TensorData]:
        outs, _ = self._compute_numpy(inputs, attrs)
        return outs

    def generate_steps(self, inputs: list[TensorData], outputs: list[TensorData], attrs: dict[str, Any], opset: int):
        _, mappings = self._compute_numpy(inputs, attrs)
        in_map = {t.name: t for t in inputs}
        out_map = {t.name: t for t in outputs}

        steps: list[AnimationStep] = []
        trace_entries: dict[str, TraceEntry] = {}
        in_targets: dict[str, list[TraceRef]] = {}
        truncated = False
        trunc_note = ""

        for idx, (oname, oc, sname, sc, val) in enumerate(mappings):
            out_td = out_map[oname]
            olin = compute_linear_index(oc, out_td.shape)
            src_td = in_map.get(sname)
            slin = compute_linear_index(sc, src_td.shape) if (src_td and sc) else 0
            ok = trace_key(oname, oc)
            trace_entries[ok] = TraceEntry(
                key=ok, tensor_id=oname, coords=oc, linear_index=olin, value=val,
                sources=[TraceRef(tensor_id=sname, coords=sc, linear_index=slin, value=val, role="input")],
                formula_zh=f"{oname}{oc} ← {sname}{sc} = {val}",
            )
            if src_td and sc:
                ik = trace_key(sname, sc)
                in_targets.setdefault(ik, []).append(TraceRef(tensor_id=oname, coords=oc, linear_index=olin, value=val, role="output"))

            if len(steps) < MAX_ANIMATION_STEPS:
                gid = f"g{idx % 4}"
                badge = f"#{idx + 1}"
                hl = [StepHighlight(tensor_id=oname, coords=oc, linear_index=olin, role="output", group_id=gid, label=badge, value=val)]
                transfers = []
                if src_td:
                    hl.append(StepHighlight(tensor_id=sname, coords=sc, linear_index=slin, role=src_td.role, group_id=gid, label=badge, value=val))
                    transfers.append(StepTransfer(from_tensor=sname, from_coords=sc, to_tensor=oname, to_coords=oc, group_id=gid, label=badge, value=val))
                steps.append(
                    AnimationStep(
                        index=idx,
                        title_zh=f"{self.zh_name}：{sname}{sc} → {oname}{oc} = {val}",
                        description_zh=f"将 {sname}{sc} 映射/写入到输出 {oname}{oc}，值为 {val}。",
                        formula_latex=rf"{oname}{oc} = {val}",
                        highlights=hl,
                        writes=[StepWrite(tensor_id=oname, coords=oc, linear_index=olin, value=val, mode="set", group_id=gid, label=badge)],
                        transfers=transfers,
                    )
                )
            else:
                truncated = True

        for ik, refs in in_targets.items():
            tname, cstr = ik.split(":")
            sc = [int(x) for x in cstr.split(",") if x != ""]
            td = in_map[tname]
            arr = tensor_data_to_ndarray(td)
            v = clean_scalar(arr[tuple(sc)] if sc else arr.item(), td.dtype)
            trace_entries[ik] = TraceEntry(key=ik, tensor_id=tname, coords=sc, linear_index=compute_linear_index(sc, td.shape), value=v, targets=refs, formula_zh=f"{tname}{sc}={v} 映射到 {len(refs)} 个输出位置。")

        if truncated:
            trunc_note = f"总步骤数 {len(mappings)} 超过 {MAX_ANIMATION_STEPS}，已截取前 {MAX_ANIMATION_STEPS} 步。"
        return steps, TraceMap(entries=trace_entries), truncated, trunc_note, {"total_steps_estimated": len(mappings)}

    def explain(self, inputs: list[TensorData], outputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ExplainPayload:
        return ExplainPayload(
            principle_zh=f"{self.zh_name}（{self.op_type}）：{self.summary_zh}",
            formulas_latex=[rf"\text{{{self.op_type}}}(X) \to Y"],
            shape_derivation_zh=f"输入 {[i.shape for i in inputs]} → 输出 {[o.shape for o in outputs]}",
            dtype_rules_zh=f"输出 dtype: {[o.dtype for o in outputs]}",
            param_stats=ParamStats(input_elements=sum(i.size for i in inputs), output_elements=sum(o.size for o in outputs)),
            code_numpy=f"# NumPy equivalent for {self.op_type}",
            code_pytorch=f"# PyTorch equivalent for {self.op_type}",
            code_cpp=f"// {self.op_type} coordinate mapping",
            onnx_doc_url=f"https://onnx.ai/onnx/operators/onnx__{self.op_type}.html",
            deployment_notes_zh="端侧部署提示：形状计算与纯结构拼接/切分算子往往在编译优化阶段被合并或转为内存视图偏移，但跨内存对齐维的 Concat/Split/Slice 可能触发 DMA 拷贝。",
        )


_SHAPE_SPECS = [
    ("Flatten", "展平", ["flatten", "拉平"], ["形状与重排"], "沿 axis 将高维张量展平为二维矩阵 [prod(:axis), prod(axis:)]。", 13, [AttrSchema(name="axis", type="int", default=1, description_zh="划分前后两维的轴位置。")]),
    ("Squeeze", "压缩单维度", ["squeeze", "降维"], ["形状与重排"], "移除长度为 1 的指定维度（或全部 1 维）。", 13, []),
    ("Unsqueeze", "插入单维度", ["unsqueeze", "升维"], ["形状与重排"], "在指定 axes 位置插入长度为 1 的新维度。", 13, []),
    ("Expand", "广播扩展", ["expand", "broadcast"], ["形状与重排"], "将长度为 1 的维度按广播规则扩展到目标形状。", 13, []),
    ("Tile", "平铺复制", ["tile", "repeat"], ["形状与重排"], "沿各轴按 repeats 次数重复平铺张量。", 13, []),
    ("Shape", "获取形状", ["shape"], ["形状计算"], "返回输入张量维度大小的一维 INT64 向量。", 15, [AttrSchema(name="start", type="int", default=0, description_zh="起始维度索引。")]),
    ("Size", "元素总数", ["size", "numel"], ["形状计算"], "返回输入张量标量元素总数（INT64）。", 13, []),
    ("Range", "等差序列", ["range", "arange"], ["形状计算"], "按 [start, limit) 与步长 delta 生成一维等差序列。", 11, []),
    ("Constant", "常量张量", ["constant", "常量"], ["形状计算"], "输出图中静态保存的常量张量。", 19, []),
    ("ConstantOfShape", "按形状生成常量", ["constantofshape", "full"], ["形状计算"], "根据给定 shape 向量生成填满固定标量 value 的张量。", 9, [AttrSchema(name="value", type="float", default=0.0, description_zh="填充常数值。")]),
    ("EyeLike", "单位矩阵生成", ["eyelike", "单位阵"], ["形状计算", "矩阵"], "生成与 2D 输入同形状的单位（或 k 对角偏移）矩阵。", 9, [AttrSchema(name="k", type="int", default=0, description_zh="对角线偏移量 k（0=主对角线）。")]),
    ("Trilu", "上下三角提取", ["trilu", "triu", "tril", "三角矩阵"], ["矩阵"], "保留上三角 (upper=1) 或下三角 (upper=0) 元素，其余置 0。", 14, [AttrSchema(name="upper", type="int", default=1, options=[0, 1], description_zh="1=上三角，0=下三角。")]),
    ("Concat", "张量拼接", ["concat", "cat", "拼接"], ["形状与重排"], "沿指定 axis 将多个张量首尾拼接为一个张量。", 13, [AttrSchema(name="axis", type="int", default=1, description_zh="拼接维度轴。")]),
    ("Split", "张量切分", ["split", "chunk", "拆分"], ["形状与重排"], "沿指定 axis 按 split 长度列表切分为多个输出张量。", 18, [AttrSchema(name="axis", type="int", default=1, description_zh="切分维度轴。")]),
    ("Slice", "张量切片", ["slice", "截取"], ["形状与重排"], "按 starts/ends/axes/steps 从输入张量截取子区域。", 13, []),
    ("Pad", "边界填充", ["pad", "padding", "填充"], ["形状与重排"], "在张量边界按 constant / reflect / edge / wrap 方式填充。", 18, [AttrSchema(name="mode", type="string", default="constant", options=["constant", "reflect", "edge", "wrap"], description_zh="填充模式。")]),
    ("CenterCropPad", "中心裁剪或填充", ["centercroppad"], ["形状与重排", "图像与采样"], "围绕中心对齐，大于目标尺寸则裁剪，小于则两边补零。", 18, []),
    ("ReverseSequence", "序列反转", ["reversesequence"], ["形状与重排"], "按每个 batch 的实际 sequence_lens 在 time_axis 上局部反转序列。", 10, [AttrSchema(name="batch_axis", type="int", default=0, description_zh="批维度"), AttrSchema(name="time_axis", type="int", default=1, description_zh="时间步维度")]),
    ("Compress", "布尔掩码压缩提取", ["compress"], ["索引与写入"], "按一维布尔 condition 筛选保留对应切片或元素。", 11, [AttrSchema(name="axis", type="int", default=1, description_zh="筛选轴。")]),
    ("OneHot", "独热编码", ["onehot", "独热"], ["索引与写入"], "将整数类别索引转换为 depth 长度的 [off_value, on_value] 独热向量。", 11, [AttrSchema(name="axis", type="int", default=-1, description_zh="插入 depth 维度的轴位置。")]),
]

for _spec in _SHAPE_SPECS:
    register_operator_instance(ShapeTransformOperator(*_spec))
