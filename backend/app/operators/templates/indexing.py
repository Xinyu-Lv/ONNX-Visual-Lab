"""Template 7: Indexing read & write operators (Gather, GatherElements, GatherND, Scatter*, TopK, NonZero, Unique)."""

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
    StepTransfer,
    StepWrite,
    TensorData,
    TraceEntry,
    TraceMap,
    TraceRef,
    ValidationResult,
)
from ..base import BaseOperator


class IndexingOperator(BaseOperator):
    def __init__(
        self,
        op_type: str,
        zh_name: str,
        aliases: list[str],
        summary_zh: str,
        default_opset: int = 18,
        attr_schemas: list[AttrSchema] | None = None,
    ):
        self.op_type = op_type
        self.zh_name = zh_name
        self.aliases = aliases
        self.summary_zh = summary_zh
        self.default_opset = default_opset
        self.attr_schemas = attr_schemas or []

    def metadata(self) -> OperatorMetadata:
        return OperatorMetadata(
            op_type=self.op_type,
            zh_name=self.zh_name,
            aliases=self.aliases,
            categories=["索引与写入"],
            summary_zh=self.summary_zh,
            support_status="demo",
            default_opset=self.default_opset,
            min_opset=1,
            attr_schemas=self.attr_schemas,
            presets=[PresetInfo(id="default", name_zh="标准教学示例", description_zh=self.summary_zh)],
            supports_bias=False,
            view_hints={"primary_view": "indexing_sync", "supports_bidirectional_trace": True},
        )

    def default_inputs(self, preset_id: str | None = None) -> tuple[list[TensorData], dict[str, Any], int]:
        op = self.op_type
        if op == "Gather":
            data = np.arange(1, 13, dtype=np.float32).reshape(4, 3)
            indices = np.array([[0, 2], [3, -1]], dtype=np.int64)
            return [ndarray_to_tensor_data("data", data, "FLOAT", "input"), ndarray_to_tensor_data("indices", indices, "INT64", "input")], {"axis": 0}, 13
        if op in ("GatherElements", "Scatter", "ScatterElements"):
            data = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.float32)
            indices = np.array([[1, 0, 2], [0, 2, 1]], dtype=np.int64)
            if op == "GatherElements":
                return [ndarray_to_tensor_data("data", data, "FLOAT", "input"), ndarray_to_tensor_data("indices", indices, "INT64", "input")], {"axis": 0}, 13
            updates = np.array([[10, 20, 30], [40, 50, 60]], dtype=np.float32)
            attrs = {"axis": 0} if op == "Scatter" else {"axis": 0, "reduction": "none"}
            return [
                ndarray_to_tensor_data("data", data, "FLOAT", "input"),
                ndarray_to_tensor_data("indices", indices, "INT64", "input"),
                ndarray_to_tensor_data("updates", updates, "FLOAT", "input"),
            ], attrs, 18 if op == "ScatterElements" else 9
        if op == "GatherND":
            data = np.arange(1, 13, dtype=np.float32).reshape(2, 2, 3)
            indices = np.array([[0, 1], [1, 0]], dtype=np.int64)
            return [ndarray_to_tensor_data("data", data, "FLOAT", "input"), ndarray_to_tensor_data("indices", indices, "INT64", "input")], {"batch_dims": 0}, 13
        if op == "ScatterND":
            data = np.zeros((3, 3), dtype=np.float32)
            indices = np.array([[0, 1], [2, 0], [0, 1]], dtype=np.int64)
            updates = np.array([5.0, 9.0, 2.0], dtype=np.float32)
            return [
                ndarray_to_tensor_data("data", data, "FLOAT", "input"),
                ndarray_to_tensor_data("indices", indices, "INT64", "input"),
                ndarray_to_tensor_data("updates", updates, "FLOAT", "input"),
            ], {"reduction": "add"}, 18
        if op == "TopK":
            x = np.array([[3.0, 1.0, 9.0, 4.0], [2.0, 8.0, 5.0, 7.0]], dtype=np.float32)
            k = np.array([2], dtype=np.int64)
            return [ndarray_to_tensor_data("X", x, "FLOAT", "input"), ndarray_to_tensor_data("K", k, "INT64", "input")], {"axis": -1, "largest": 1, "sorted": 1}, 11
        if op == "NonZero":
            x = np.array([[0.0, 2.0, 0.0], [4.0, 0.0, 6.0]], dtype=np.float32)
            return [ndarray_to_tensor_data("X", x, "FLOAT", "input")], {}, 13
        if op == "Unique":
            x = np.array([3.0, 1.0, 2.0, 1.0, 3.0, 4.0], dtype=np.float32)
            return [ndarray_to_tensor_data("X", x, "FLOAT", "input")], {"sorted": 1}, 11
        return [], {}, self.default_opset

    def validate(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ValidationResult:
        errors: list[FieldError] = []
        op = self.op_type
        if op == "Gather":
            rank = len(inputs[0].shape)
            ax = int(attrs.get("axis", 0))
            na = ax + rank if ax < 0 else ax
            if na < 0 or na >= rank:
                errors.append(FieldError(field="attrs.axis", message_zh=f"axis={ax} 越界。"))
            else:
                dim = inputs[0].shape[na]
                for v in inputs[1].flat:
                    iv = int(v)
                    if iv < -dim or iv >= dim:
                        errors.append(FieldError(field="inputs.indices", message_zh=f"索引 {iv} 超出轴 {na} 长度 {dim} 的合法范围 [-{dim}, {dim-1}]。"))
                        break
        elif op in ("GatherElements", "Scatter", "ScatterElements"):
            rank = len(inputs[0].shape)
            ax = int(attrs.get("axis", 0))
            na = ax + rank if ax < 0 else ax
            if na < 0 or na >= rank:
                errors.append(FieldError(field="attrs.axis", message_zh=f"axis={ax} 越界。"))
            elif len(inputs[1].shape) != rank:
                errors.append(FieldError(field="inputs.indices.shape", message_zh=f"{op} 要求 indices 与 data 维度秩相同（{rank}）。"))
            elif op in ("Scatter", "ScatterElements") and len(inputs) >= 3 and inputs[2].shape != inputs[1].shape:
                errors.append(FieldError(field="inputs.updates.shape", message_zh="updates 形状必须与 indices 完全一致。"))
            else:
                dim = inputs[0].shape[na]
                for v in inputs[1].flat:
                    iv = int(v)
                    if iv < -dim or iv >= dim:
                        errors.append(FieldError(field="inputs.indices", message_zh=f"索引 {iv} 越界（轴长度={dim}）。"))
                        break
        elif op == "TopK":
            rank = len(inputs[0].shape)
            ax = int(attrs.get("axis", -1))
            na = ax + rank if ax < 0 else ax
            k = int(inputs[1].flat[0]) if len(inputs) >= 2 and len(inputs[1].flat) > 0 else 1
            if na < 0 or na >= rank:
                errors.append(FieldError(field="attrs.axis", message_zh=f"TopK axis={ax} 越界。"))
            elif k < 0 or k > inputs[0].shape[na]:
                errors.append(FieldError(field="inputs.K", message_zh=f"K={k} 超出该轴长度 {inputs[0].shape[na]}。"))
        elif op == "ScatterND":
            data_s = inputs[0].shape
            idx_s = inputs[1].shape
            if not idx_s:
                errors.append(FieldError(field="inputs.indices.shape", message_zh="ScatterND indices 至少为 1D。"))
            else:
                k = idx_s[-1]
                if k > len(data_s):
                    errors.append(FieldError(field="inputs.indices.shape", message_zh=f"indices 最后一维 k={k} 不能大于 data 维度数 {len(data_s)}。"))
                else:
                    expected_upd = idx_s[:-1] + data_s[k:]
                    if inputs[2].shape != expected_upd:
                        errors.append(FieldError(field="inputs.updates.shape", message_zh=f"updates 形状应为 {expected_upd}，当前为 {inputs[2].shape}。"))
        return ValidationResult(valid=len(errors) == 0, errors=errors)

    def _run(self, inputs: list[TensorData], attrs: dict[str, Any]) -> tuple[list[TensorData], list[dict[str, Any]]]:
        op = self.op_type
        arr0 = tensor_data_to_ndarray(inputs[0])
        records: list[dict[str, Any]] = []

        if op == "Gather":
            idx_arr = tensor_data_to_ndarray(inputs[1]).astype(np.int64)
            ax = int(attrs.get("axis", 0))
            if ax < 0:
                ax += arr0.ndim
            norm_idx = np.where(idx_arr < 0, idx_arr + arr0.shape[ax], idx_arr)
            out = np.take(arr0, norm_idx, axis=ax)
            for lin in range(out.size):
                oc = coords_from_linear(lin, list(out.shape))
                idx_c = oc[ax:ax + idx_arr.ndim]
                raw_i = int(idx_arr[tuple(idx_c)] if idx_c else idx_arr.item())
                ni = int(norm_idx[tuple(idx_c)] if idx_c else norm_idx.item())
                ic = oc[:ax] + [ni] + oc[ax + idx_arr.ndim:]
                records.append({"out_name": "output", "oc": oc, "src": [("data", ic, "input"), ("indices", idx_c, "input")], "val": clean_scalar(out[tuple(oc)], inputs[0].dtype), "mode": "set", "desc": f"indices{idx_c}={raw_i}→取 data{ic}"})
            return [ndarray_to_tensor_data("output", out, inputs[0].dtype, "output")], records

        if op == "GatherElements":
            idx_arr = tensor_data_to_ndarray(inputs[1]).astype(np.int64)
            ax = int(attrs.get("axis", 0))
            if ax < 0:
                ax += arr0.ndim
            norm_idx = np.where(idx_arr < 0, idx_arr + arr0.shape[ax], idx_arr)
            out = np.take_along_axis(arr0, norm_idx, axis=ax)
            for lin in range(out.size):
                oc = coords_from_linear(lin, list(out.shape))
                ni = int(norm_idx[tuple(oc)])
                ic = list(oc)
                ic[ax] = ni
                records.append({"out_name": "output", "oc": oc, "src": [("data", ic, "input"), ("indices", oc, "input")], "val": clean_scalar(out[tuple(oc)], inputs[0].dtype), "mode": "set", "desc": f"沿轴 {ax} 从 data{ic} 抓取"})
            return [ndarray_to_tensor_data("output", out, inputs[0].dtype, "output")], records

        if op == "GatherND":
            idx_arr = tensor_data_to_ndarray(inputs[1]).astype(np.int64)
            bdims = int(attrs.get("batch_dims", 0))
            k = idx_arr.shape[-1]
            out_shape = list(idx_arr.shape[:-1]) + list(arr0.shape[bdims + k:])
            out = np.zeros(out_shape, dtype=arr0.dtype)
            for idx_prefix in np.ndindex(*idx_arr.shape[:-1]):
                coord_tuple = [int(x) for x in idx_arr[idx_prefix].tolist()]
                src_prefix = tuple(idx_prefix[:bdims]) + tuple(coord_tuple)
                sub = arr0[src_prefix]
                out[idx_prefix] = sub
                for sub_c in (np.ndindex(*sub.shape) if np.ndim(sub) > 0 else [()]):
                    oc = list(idx_prefix) + list(sub_c)
                    ic = list(src_prefix) + list(sub_c)
                    records.append({"out_name": "output", "oc": oc, "src": [("data", ic, "input"), ("indices", list(idx_prefix) + [0], "input")], "val": clean_scalar(out[tuple(oc)], inputs[0].dtype), "mode": "set", "desc": f"坐标元组 {coord_tuple} → data{ic}"})
            return [ndarray_to_tensor_data("output", out, inputs[0].dtype, "output")], records

        if op in ("Scatter", "ScatterElements"):
            idx_arr = tensor_data_to_ndarray(inputs[1]).astype(np.int64)
            upd_arr = tensor_data_to_ndarray(inputs[2])
            ax = int(attrs.get("axis", 0))
            if ax < 0:
                ax += arr0.ndim
            red = str(attrs.get("reduction", "none"))
            out = arr0.copy()
            # First record baseline copy of data
            for uc in np.ndindex(*upd_arr.shape):
                uc_l = list(uc)
                raw_i = int(idx_arr[uc])
                ni = raw_i + arr0.shape[ax] if raw_i < 0 else raw_i
                oc = list(uc)
                oc[ax] = ni
                uv = upd_arr[uc]
                if red == "add":
                    out[tuple(oc)] = out[tuple(oc)] + uv
                elif red == "mul":
                    out[tuple(oc)] = out[tuple(oc)] * uv
                elif red == "max":
                    out[tuple(oc)] = max(out[tuple(oc)], uv)
                elif red == "min":
                    out[tuple(oc)] = min(out[tuple(oc)], uv)
                else:
                    out[tuple(oc)] = uv
                records.append({"out_name": "output", "oc": oc, "src": [("updates", uc_l, "input"), ("indices", uc_l, "input")], "val": clean_scalar(out[tuple(oc)], inputs[0].dtype), "mode": "set", "desc": f"updates{uc_l}={clean_scalar(uv, inputs[0].dtype)} ({red})→ output{oc}"})
            return [ndarray_to_tensor_data("output", out, inputs[0].dtype, "output")], records

        if op == "ScatterND":
            idx_arr = tensor_data_to_ndarray(inputs[1]).astype(np.int64)
            upd_arr = tensor_data_to_ndarray(inputs[2])
            red = str(attrs.get("reduction", "none"))
            out = arr0.copy()
            for prefix in np.ndindex(*idx_arr.shape[:-1]):
                coord = [int(x) for x in idx_arr[prefix].tolist()]
                sub_upd = upd_arr[prefix]
                if red == "add":
                    out[tuple(coord)] = out[tuple(coord)] + sub_upd
                elif red == "mul":
                    out[tuple(coord)] = out[tuple(coord)] * sub_upd
                elif red == "max":
                    out[tuple(coord)] = np.maximum(out[tuple(coord)], sub_upd)
                elif red == "min":
                    out[tuple(coord)] = np.minimum(out[tuple(coord)], sub_upd)
                else:
                    out[tuple(coord)] = sub_upd
                new_val = clean_scalar(out[tuple(coord)] if np.ndim(out[tuple(coord)]) == 0 else out[tuple(coord)].flat[0], inputs[0].dtype)
                records.append({"out_name": "output", "oc": coord, "src": [("updates", list(prefix), "input"), ("indices", list(prefix) + [0], "input")], "val": new_val, "mode": "set", "desc": f"坐标 {coord} 执行 {red} 写入 → {new_val}"})
            return [ndarray_to_tensor_data("output", out, inputs[0].dtype, "output")], records

        if op == "TopK":
            k = int(inputs[1].flat[0])
            ax = int(attrs.get("axis", -1))
            if ax < 0:
                ax += arr0.ndim
            largest = bool(int(attrs.get("largest", 1)))
            order = np.argsort(-arr0 if largest else arr0, axis=ax, kind="stable")
            slc = [slice(None)] * arr0.ndim
            slc[ax] = slice(0, k)
            top_idx = order[tuple(slc)].astype(np.int64)
            top_val = np.take_along_axis(arr0, top_idx, axis=ax)
            for lin in range(top_val.size):
                oc = coords_from_linear(lin, list(top_val.shape))
                src_i = int(top_idx[tuple(oc)])
                ic = list(oc)
                ic[ax] = src_i
                records.append({"out_name": "Values", "oc": oc, "src": [("X", ic, "input")], "val": clean_scalar(top_val[tuple(oc)], inputs[0].dtype), "mode": "set", "desc": f"第 {oc[ax]+1} 极值来自 X{ic} (下标 {src_i})", "extra_write": ("Indices", oc, src_i)})
            return [
                ndarray_to_tensor_data("Values", top_val, inputs[0].dtype, "output"),
                ndarray_to_tensor_data("Indices", top_idx, "INT64", "output"),
            ], records

        if op == "NonZero":
            nz = np.argwhere(arr0 != 0).T.astype(np.int64)
            for col in range(nz.shape[1]):
                ic = nz[:, col].tolist()
                for r in range(nz.shape[0]):
                    records.append({"out_name": "Y", "oc": [r, col], "src": [("X", ic, "input")], "val": int(nz[r, col]), "mode": "set", "desc": f"非零元素 X{ic}={clean_scalar(arr0[tuple(ic)], inputs[0].dtype)} 第 {r} 维坐标"})
            return [ndarray_to_tensor_data("Y", nz, "INT64", "output")], records

        if op == "Unique":
            is_sorted = bool(int(attrs.get("sorted", 1)))
            vals, first_idx = np.unique(arr0, return_index=True)
            if not is_sorted:
                order = np.argsort(first_idx)
                vals = vals[order]
                first_idx = first_idx[order]
            for oi, (v, si) in enumerate(zip(vals.tolist(), first_idx.tolist())):
                ic = coords_from_linear(int(si), list(arr0.shape))
                records.append({"out_name": "Y", "oc": [oi], "src": [("X", ic, "input")], "val": clean_scalar(v, inputs[0].dtype), "mode": "set", "desc": f"唯一值 {clean_scalar(v, inputs[0].dtype)} 首次出现于 X{ic}"})
            return [ndarray_to_tensor_data("Y", vals.astype(arr0.dtype), inputs[0].dtype, "output")], records

        return [], []

    def infer_shape(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> dict[str, Any]:
        outs, _ = self._run(inputs, attrs)
        return {"output_shapes": [o.shape for o in outs], "derivation_zh": f"{self.op_type}: {[i.shape for i in inputs]} → {[o.shape for o in outs]}。"}

    def compute(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> list[TensorData]:
        outs, _ = self._run(inputs, attrs)
        return outs

    def generate_steps(self, inputs: list[TensorData], outputs: list[TensorData], attrs: dict[str, Any], opset: int):
        _, records = self._run(inputs, attrs)
        in_map = {t.name: t for t in inputs}
        out_map = {t.name: t for t in outputs}

        steps: list[AnimationStep] = []
        trace_entries: dict[str, TraceEntry] = {}

        # For Scatter*, pre-seed unmodified cells in step 0 or write baseline first
        for idx, rec in enumerate(records):
            oname = rec["out_name"]
            oc = rec["oc"]
            val = rec["val"]
            out_td = out_map[oname]
            olin = compute_linear_index(oc, out_td.shape)
            gid = f"g{idx % 4}"
            badge = f"#{idx + 1}"
            hl = [StepHighlight(tensor_id=oname, coords=oc, linear_index=olin, role="output", group_id=gid, label=badge, value=val)]
            writes = [StepWrite(tensor_id=oname, coords=oc, linear_index=olin, value=val, mode="set", group_id=gid, label=badge)]
            transfers = []
            sources = []

            for sname, sc, srole in rec["src"]:
                std = in_map.get(sname)
                if std and len(sc) == len(std.shape):
                    arr_s = tensor_data_to_ndarray(std)
                    sv = clean_scalar(arr_s[tuple(sc)] if sc else arr_s.item(), std.dtype)
                    slin = compute_linear_index(sc, std.shape)
                    hl.append(StepHighlight(tensor_id=sname, coords=sc, linear_index=slin, role=srole, group_id=gid, label=badge, value=sv))
                    sources.append(TraceRef(tensor_id=sname, coords=sc, linear_index=slin, value=sv, role=srole))
                    if sname in ("data", "X", "updates"):
                        transfers.append(StepTransfer(from_tensor=sname, from_coords=sc, to_tensor=oname, to_coords=oc, group_id=gid, label=badge, value=val))

            if "extra_write" in rec:
                ex_name, ex_c, ex_v = rec["extra_write"]
                ex_td = out_map[ex_name]
                ex_lin = compute_linear_index(ex_c, ex_td.shape)
                hl.append(StepHighlight(tensor_id=ex_name, coords=ex_c, linear_index=ex_lin, role="output", group_id=gid, label=badge, value=ex_v))
                writes.append(StepWrite(tensor_id=ex_name, coords=ex_c, linear_index=ex_lin, value=ex_v, mode="set", group_id=gid, label=badge))

            trace_entries[trace_key(oname, oc)] = TraceEntry(key=trace_key(oname, oc), tensor_id=oname, coords=oc, linear_index=olin, value=val, sources=sources, formula_zh=rec["desc"])
            if len(steps) < MAX_ANIMATION_STEPS:
                steps.append(
                    AnimationStep(
                        index=idx,
                        title_zh=f"{self.zh_name}: {rec['desc']}",
                        description_zh=rec["desc"],
                        formula_latex=rf"{oname}{oc} = {val}",
                        highlights=hl,
                        writes=writes,
                        transfers=transfers,
                    )
                )

        return steps, TraceMap(entries=trace_entries), False, "", {"total_steps_estimated": len(records)}

    def explain(self, inputs: list[TensorData], outputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ExplainPayload:
        return ExplainPayload(
            principle_zh=f"{self.zh_name}（{self.op_type}）：{self.summary_zh}",
            formulas_latex=[rf"\text{{{self.op_type}}}(\text{{data}}, \text{{indices}}) \to \text{{output}}"],
            shape_derivation_zh=f"输入 {[i.shape for i in inputs]} → 输出 {[o.shape for o in outputs]}",
            dtype_rules_zh=f"索引通常为 INT32/INT64；输出类型 {[o.dtype for o in outputs]}。",
            param_stats=ParamStats(input_elements=sum(i.size for i in inputs), output_elements=sum(o.size for o in outputs)),
            code_numpy=f"# NumPy indexing equivalent for {self.op_type}",
            code_pytorch=f"# PyTorch indexing equivalent for {self.op_type}",
            code_cpp=f"// {self.op_type} index lookup/write",
            onnx_doc_url=f"https://onnx.ai/onnx/operators/onnx__{self.op_type}.html",
            deployment_notes_zh="端侧部署提示：动态索引读取/写入（GatherND、ScatterND、NonZero）常导致输出形状动态化或非连续访存，在 NPU 上容易触发 CPU 回退。",
        )


for _idx_spec in [
    ("Gather", "按索引查表收集", ["gather", "embedding", "查表"], "沿指定 axis 用 indices 抽取切片并嵌入输出形状。", 13, [AttrSchema(name="axis", type="int", default=0, description_zh="查表维度轴。")]),
    ("GatherElements", "按元素索引取值", ["逐元素坐标收集", "gatherelements", "按轴索引"], "沿 axis 根据同秩索引矩阵逐位置读取数据。", 13, [AttrSchema(name="axis", type="int", default=0, description_zh="索引轴。")]),
    ("GatherND", "多维坐标块收集", ["gathernd", "多维索引"], "使用坐标元组列表从数据张量抽取多维切片。", 13, [AttrSchema(name="batch_dims", type="int", default=0, description_zh="前导批维数。")]),
    ("Scatter", "散布写入（旧版）", ["scatter"], "ONNX Opset 9 沿 axis 散布更新（等价于 ScatterElements）。", 9, [AttrSchema(name="axis", type="int", default=0, description_zh="写入轴。")]),
    ("ScatterElements", "逐元素散布写入", ["scatterelements"], "沿 axis 将 updates 写入（或 add/mul/max/min 归约）data 副本。", 18, [AttrSchema(name="axis", type="int", default=0, description_zh="写入轴。"), AttrSchema(name="reduction", type="string", default="none", options=["none", "add", "mul", "max", "min"], description_zh="冲突写入规约方式。")]),
    ("ScatterND", "多维散布写入", ["scatternd"], "按多维坐标列表将 updates 写入或累加到 data 副本。", 18, [AttrSchema(name="reduction", type="string", default="none", options=["none", "add", "mul", "max", "min"], description_zh="冲突写入规约方式。")]),
    ("TopK", "前 K 极值提取", ["topk", "排序取前k"], "沿 axis 返回前 K 个最大（或最小）元素及其下标。", 11, [AttrSchema(name="axis", type="int", default=-1, description_zh="排序轴。"), AttrSchema(name="largest", type="int", default=1, options=[0, 1], description_zh="1=取最大，0=取最小。"), AttrSchema(name="sorted", type="int", default=1, options=[0, 1], description_zh="是否按序返回。")]),
    ("NonZero", "非零元素坐标提取", ["nonzero", "找非零"], "返回所有非零元素的多维坐标，输出 [rank, N_nonzero]。", 13, []),
    ("Unique", "唯一值去重", ["unique", "去重"], "提取输入张量中不重复的元素集合。", 11, [AttrSchema(name="sorted", type="int", default=1, options=[0, 1], description_zh="1=升序排列。")]),
]:
    register_operator_instance(IndexingOperator(*_idx_spec))
