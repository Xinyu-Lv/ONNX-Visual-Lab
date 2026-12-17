"""Template 12: Image interpolation & spatial sampling operators (Resize, Upsample, GridSample, RoiAlign, AffineGrid)."""

from __future__ import annotations

from typing import Any
import numpy as np

from ...core.registry import register_operator_instance
from ...core.tensor_utils import (
    MAX_ANIMATION_STEPS,
    clean_scalar,
    compute_linear_index,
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
    PartialCalcItem,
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


def _coord_transform(x_resized: int, scale: float, length_orig: int, length_resized: int, ctm: str) -> float:
    if ctm == "align_corners":
        if length_resized <= 1:
            return 0.0
        return x_resized * (length_orig - 1) / (length_resized - 1)
    if ctm == "asymmetric":
        return x_resized / scale
    if ctm == "pytorch_half_pixel":
        if length_resized <= 1:
            return 0.0
        return (x_resized + 0.5) / scale - 0.5
    # default half_pixel
    return (x_resized + 0.5) / scale - 0.5


def _reflect_coord(x: float, low: int, high: int) -> float:
    if low >= high:
        return float(low)
    span = high - low
    if x < low:
        x = low + (low - x)
    while x < low or x > high:
        if x > high:
            x = high - (x - high)
        if x < low:
            x = low + (low - x)
    return float(np.clip(x, low, high))


class ImageSamplingOperator(BaseOperator):
    def __init__(self, op_type: str, zh_name: str, aliases: list[str], summary_zh: str, default_opset: int = 19, attr_schemas: list[AttrSchema] | None = None):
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
            categories=["图像与采样"],
            summary_zh=self.summary_zh,
            support_status="demo",
            default_opset=self.default_opset,
            min_opset=1,
            attr_schemas=self.attr_schemas,
            presets=[PresetInfo(id="default", name_zh="标准采样/插值教学示例", description_zh=self.summary_zh)],
            supports_bias=False,
            view_hints={"primary_view": "image_sampling", "supports_bidirectional_trace": True},
        )

    def default_inputs(self, preset_id: str | None = None) -> tuple[list[TensorData], dict[str, Any], int]:
        op = self.op_type
        if op == "Resize":
            x = np.array([[[[1.0, 3.0], [5.0, 7.0]]]], dtype=np.float32)
            roi = np.array([], dtype=np.float32)
            scales = np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32)
            return [
                ndarray_to_tensor_data("X", x, "FLOAT", "input"),
                ndarray_to_tensor_data("roi", roi, "FLOAT", "input"),
                ndarray_to_tensor_data("scales", scales, "FLOAT", "input"),
            ], {"mode": "linear", "coordinate_transformation_mode": "half_pixel"}, 19
        if op == "Upsample":
            x = np.array([[[[1.0, 3.0], [5.0, 7.0]]]], dtype=np.float32)
            scales = np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32)
            return [ndarray_to_tensor_data("X", x, "FLOAT", "input"), ndarray_to_tensor_data("scales", scales, "FLOAT", "input")], {"mode": "linear"}, 9
        if op == "GridSample":
            x = np.array([[[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]]], dtype=np.float32)
            grid = np.array([[[[-1.0, -1.0], [0.0, 0.0]], [[0.5, 0.5], [1.0, 1.0]]]], dtype=np.float32)  # [1, 2, 2, 2]
            return [ndarray_to_tensor_data("X", x, "FLOAT", "input"), ndarray_to_tensor_data("grid", grid, "FLOAT", "input")], {"mode": "linear", "padding_mode": "zeros", "align_corners": 0}, 20
        if op == "RoiAlign":
            x = np.arange(1, 17, dtype=np.float32).reshape(1, 1, 4, 4)
            rois = np.array([[0.0, 0.0, 3.0, 3.0]], dtype=np.float32)
            batch_idx = np.array([0], dtype=np.int64)
            return [
                ndarray_to_tensor_data("X", x, "FLOAT", "input"),
                ndarray_to_tensor_data("rois", rois, "FLOAT", "input"),
                ndarray_to_tensor_data("batch_indices", batch_idx, "INT64", "input"),
            ], {"output_height": 2, "output_width": 2, "spatial_scale": 1.0, "sampling_ratio": 1, "mode": "avg", "coordinate_transformation_mode": "half_pixel"}, 16
        if op == "AffineGrid":
            theta = np.array([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], dtype=np.float32)
            size = np.array([1, 1, 2, 2], dtype=np.int64)
            return [ndarray_to_tensor_data("theta", theta, "FLOAT", "input"), ndarray_to_tensor_data("size", size, "INT64", "input")], {"align_corners": 0}, 20
        return [], {}, self.default_opset

    def validate(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ValidationResult:
        if not inputs:
            return ValidationResult(valid=False, errors=[FieldError(field="inputs", message_zh="缺少输入张量。")])
        if self.op_type in ("Resize", "Upsample", "GridSample", "RoiAlign") and len(inputs[0].shape) != 4:
            return ValidationResult(valid=False, errors=[FieldError(field="inputs.X.shape", message_zh=f"{self.op_type} 要求 4D 输入 [N,C,H,W]。")])
        return ValidationResult(valid=True)

    def _run_sampling(self, inputs: list[TensorData], attrs: dict[str, Any]):
        op = self.op_type
        records: list[dict[str, Any]] = []

        if op in ("Resize", "Upsample"):
            x = tensor_data_to_ndarray(inputs[0]).astype(np.float64)
            scales_td = inputs[2] if op == "Resize" and len(inputs) >= 3 else inputs[1]
            scales = [float(s) for s in scales_td.flat] if scales_td.size > 0 else [1.0, 1.0, 1.0, 1.0]
            mode = str(attrs.get("mode", "linear"))
            ctm = str(attrs.get("coordinate_transformation_mode", "asymmetric" if op == "Upsample" else "half_pixel"))
            n, c, h_in, w_in = x.shape
            h_out = max(1, int(np.floor(h_in * scales[2])))
            w_out = max(1, int(np.floor(w_in * scales[3])))
            out = np.zeros((n, c, h_out, w_out), dtype=np.float64)
            for ni in range(n):
                for ci in range(c):
                    for ho in range(h_out):
                        sy = _coord_transform(ho, scales[2], h_in, h_out, ctm)
                        for wo in range(w_out):
                            sx = _coord_transform(wo, scales[3], w_in, w_out, ctm)
                            if mode == "nearest":
                                iy = int(np.clip(np.floor(sy + 1e-6), 0, h_in - 1))
                                ix = int(np.clip(np.floor(sx + 1e-6), 0, w_in - 1))
                                val = x[ni, ci, iy, ix]
                                nbrs = [([ni, ci, iy, ix], float(val), 1.0)]
                            else:
                                sy_c = float(np.clip(sy, 0.0, h_in - 1))
                                sx_c = float(np.clip(sx, 0.0, w_in - 1))
                                y0 = int(np.floor(sy_c))
                                x0 = int(np.floor(sx_c))
                                y1 = min(y0 + 1, h_in - 1)
                                x1 = min(x0 + 1, w_in - 1)
                                dy = sy_c - y0
                                dx = sx_c - x0
                                w00, w01, w10, w11 = (1 - dy) * (1 - dx), (1 - dy) * dx, dy * (1 - dx), dy * dx
                                val = w00 * x[ni, ci, y0, x0] + w01 * x[ni, ci, y0, x1] + w10 * x[ni, ci, y1, x0] + w11 * x[ni, ci, y1, x1]
                                nbrs = [
                                    ([ni, ci, y0, x0], float(x[ni, ci, y0, x0]), w00),
                                    ([ni, ci, y0, x1], float(x[ni, ci, y0, x1]), w01),
                                    ([ni, ci, y1, x0], float(x[ni, ci, y1, x0]), w10),
                                    ([ni, ci, y1, x1], float(x[ni, ci, y1, x1]), w11),
                                ]
                            out[ni, ci, ho, wo] = val
                            records.append({"oc": [ni, ci, ho, wo], "sy": round(sy, 3), "sx": round(sx, 3), "val": clean_scalar(val, inputs[0].dtype), "nbrs": nbrs})
            return [ndarray_to_tensor_data("Y", out, inputs[0].dtype, "output")], records

        if op == "GridSample":
            x = tensor_data_to_ndarray(inputs[0]).astype(np.float64)
            grid = tensor_data_to_ndarray(inputs[1]).astype(np.float64)
            mode = str(attrs.get("mode", "bilinear"))
            pad_mode = str(attrs.get("padding_mode", "zeros"))
            ac = bool(int(attrs.get("align_corners", 0)))
            n, c, h_in, w_in = x.shape
            _, h_out, w_out, _ = grid.shape
            out = np.zeros((n, c, h_out, w_out), dtype=np.float64)

            def denorm(coord: float, size: int) -> float:
                if ac:
                    return (coord + 1.0) * 0.5 * (size - 1)
                return ((coord + 1.0) * size - 1.0) * 0.5

            def sample_pixel(ni: int, ci: int, iy: int, ix: int) -> float:
                if pad_mode == "border":
                    iy = int(np.clip(iy, 0, h_in - 1))
                    ix = int(np.clip(ix, 0, w_in - 1))
                    return float(x[ni, ci, iy, ix])
                if pad_mode == "reflection":
                    ry = int(round(_reflect_coord(float(iy), 0, h_in - 1)))
                    rx = int(round(_reflect_coord(float(ix), 0, w_in - 1)))
                    return float(x[ni, ci, ry, rx])
                if 0 <= iy < h_in and 0 <= ix < w_in:
                    return float(x[ni, ci, iy, ix])
                return 0.0

            for ni in range(n):
                for ci in range(c):
                    for ho in range(h_out):
                        for wo in range(w_out):
                            gx, gy = float(grid[ni, ho, wo, 0]), float(grid[ni, ho, wo, 1])
                            sx = denorm(gx, w_in)
                            sy = denorm(gy, h_in)
                            if pad_mode == "border":
                                sx = float(np.clip(sx, 0, w_in - 1))
                                sy = float(np.clip(sy, 0, h_in - 1))
                            elif pad_mode == "reflection":
                                sx = _reflect_coord(sx, 0, w_in - 1)
                                sy = _reflect_coord(sy, 0, h_in - 1)
                            if mode == "nearest":
                                iy, ix = int(round(sy)), int(round(sx))
                                val = sample_pixel(ni, ci, iy, ix)
                                nbrs = [([ni, ci, iy, ix], val, 1.0)]
                            else:
                                y0, x0 = int(np.floor(sy)), int(np.floor(sx))
                                y1, x1 = y0 + 1, x0 + 1
                                dy, dx = sy - y0, sx - x0
                                w00, w01, w10, w11 = (1 - dy) * (1 - dx), (1 - dy) * dx, dy * (1 - dx), dy * dx
                                v00, v01 = sample_pixel(ni, ci, y0, x0), sample_pixel(ni, ci, y0, x1)
                                v10, v11 = sample_pixel(ni, ci, y1, x0), sample_pixel(ni, ci, y1, x1)
                                val = w00 * v00 + w01 * v01 + w10 * v10 + w11 * v11
                                nbrs = [([ni, ci, y0, x0], v00, w00), ([ni, ci, y0, x1], v01, w01), ([ni, ci, y1, x0], v10, w10), ([ni, ci, y1, x1], v11, w11)]
                            out[ni, ci, ho, wo] = val
                            records.append({"oc": [ni, ci, ho, wo], "sy": round(sy, 3), "sx": round(sx, 3), "gx": gx, "gy": gy, "val": clean_scalar(val, inputs[0].dtype), "nbrs": nbrs})
            return [ndarray_to_tensor_data("Y", out, inputs[0].dtype, "output")], records

        if op == "RoiAlign":
            x = tensor_data_to_ndarray(inputs[0]).astype(np.float64)
            rois = tensor_data_to_ndarray(inputs[1]).astype(np.float64)
            bidx = tensor_data_to_ndarray(inputs[2]).astype(np.int64)
            oh, ow = int(attrs.get("output_height", 2)), int(attrs.get("output_width", 2))
            sc = float(attrs.get("spatial_scale", 1.0))
            sratio = int(attrs.get("sampling_ratio", 1))
            ctm = str(attrs.get("coordinate_transformation_mode", "half_pixel"))
            mode = str(attrs.get("mode", "avg"))
            _, c, h_in, w_in = x.shape
            num_rois = rois.shape[0]
            out = np.zeros((num_rois, c, oh, ow), dtype=np.float64)
            offset = -0.5 if ctm == "half_pixel" else 0.0

            def bilerp(ni: int, ci: int, y: float, x_c: float) -> float:
                if y < -1.0 or y > h_in or x_c < -1.0 or x_c > w_in:
                    return 0.0
                y = min(max(y, 0.0), h_in - 1)
                x_c = min(max(x_c, 0.0), w_in - 1)
                y0, x0 = int(np.floor(y)), int(np.floor(x_c))
                y1, x1 = min(y0 + 1, h_in - 1), min(x0 + 1, w_in - 1)
                dy, dx = y - y0, x_c - x0
                return (1 - dy) * (1 - dx) * x[ni, ci, y0, x0] + (1 - dy) * dx * x[ni, ci, y0, x1] + dy * (1 - dx) * x[ni, ci, y1, x0] + dy * dx * x[ni, ci, y1, x1]

            for r_i in range(num_rois):
                ni = int(bidx[r_i])
                x1_r, y1_r, x2_r, y2_r = rois[r_i] * sc + offset
                roi_w = max(x2_r - x1_r, 1.0 if ctm == "output_half_pixel" else 0.0)
                roi_h = max(y2_r - y1_r, 1.0 if ctm == "output_half_pixel" else 0.0)
                bin_h, bin_w = roi_h / oh, roi_w / ow
                gh = sratio if sratio > 0 else int(np.ceil(bin_h))
                gw = sratio if sratio > 0 else int(np.ceil(bin_w))
                for ci in range(c):
                    for ph in range(oh):
                        for pw in range(ow):
                            samples = []
                            for iy in range(gh):
                                sy = y1_r + ph * bin_h + (iy + 0.5) * bin_h / gh
                                for ix in range(gw):
                                    sx = x1_r + pw * bin_w + (ix + 0.5) * bin_w / gw
                                    samples.append(bilerp(ni, ci, sy, sx))
                            val = float(np.max(samples) if mode == "max" else np.mean(samples))
                            out[r_i, ci, ph, pw] = val
                            records.append({"oc": [r_i, ci, ph, pw], "sy": round(y1_r + (ph + 0.5) * bin_h, 2), "sx": round(x1_r + (pw + 0.5) * bin_w, 2), "val": clean_scalar(val, inputs[0].dtype), "nbrs": []})
            return [ndarray_to_tensor_data("Y", out, inputs[0].dtype, "output")], records

        if op == "AffineGrid":
            theta = tensor_data_to_ndarray(inputs[0]).astype(np.float64)
            size = [int(v) for v in inputs[1].flat]
            ac = bool(int(attrs.get("align_corners", 0)))
            n, _, h, w = size
            xs = np.linspace(-1.0, 1.0, w) if ac else (np.arange(w) * 2.0 + 1.0 - w) / w
            ys = np.linspace(-1.0, 1.0, h) if ac else (np.arange(h) * 2.0 + 1.0 - h) / h
            grid_x, grid_y = np.meshgrid(xs, ys)
            base = np.stack([grid_x, grid_y, np.ones_like(grid_x)], axis=-1).reshape(-1, 3)  # [H*W, 3]
            out = np.zeros((n, h, w, 2), dtype=np.float64)
            for ni in range(n):
                mapped = base @ theta[ni].T
                out[ni] = mapped.reshape(h, w, 2)
                for ho in range(h):
                    for wo in range(w):
                        for d in range(2):
                            records.append({"oc": [ni, ho, wo, d], "sy": float(grid_y[ho, wo]), "sx": float(grid_x[ho, wo]), "val": clean_scalar(out[ni, ho, wo, d], inputs[0].dtype), "nbrs": []})
            return [ndarray_to_tensor_data("grid", out, inputs[0].dtype, "output")], records

        return [], []

    def infer_shape(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> dict[str, Any]:
        outs, _ = self._run_sampling(inputs, attrs)
        return {"output_shapes": [outs[0].shape], "derivation_zh": f"{self.op_type} → {outs[0].shape}。"}

    def compute(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> list[TensorData]:
        outs, _ = self._run_sampling(inputs, attrs)
        return outs

    def generate_steps(self, inputs: list[TensorData], outputs: list[TensorData], attrs: dict[str, Any], opset: int):
        _, records = self._run_sampling(inputs, attrs)
        out_td = outputs[0]
        x_td = inputs[0]
        steps: list[AnimationStep] = []
        trace_entries: dict[str, TraceEntry] = {}

        for idx, rec in enumerate(records):
            oc = rec["oc"]
            val = rec["val"]
            olin = compute_linear_index(oc, out_td.shape)
            hl = [StepHighlight(tensor_id=out_td.name, coords=oc, linear_index=olin, role="output", group_id="out", label=f"#{idx+1}", value=val)]
            partials = []
            sources = []
            for n_i, (nc, nv, nw) in enumerate(rec["nbrs"]):
                if all(0 <= nc[d] < x_td.shape[d] for d in range(len(x_td.shape))):
                    nlin = compute_linear_index(nc, x_td.shape)
                    hl.append(StepHighlight(tensor_id=x_td.name, coords=nc, linear_index=nlin, role="input", group_id=f"g{n_i%4}", label=f"w={round(nw,2)}", value=clean_scalar(nv, x_td.dtype)))
                    sources.append(TraceRef(tensor_id=x_td.name, coords=nc, linear_index=nlin, value=clean_scalar(nv, x_td.dtype), role="input", note_zh=f"权重 {round(nw, 3)}"))
                partials.append(PartialCalcItem(label=f"邻域 {nc}", input_coords=nc, input_val=round(nv, 3), weight_val=round(nw, 3), product=round(nv * nw, 3), running_sum=val))

            trace_entries[trace_key(out_td.name, oc)] = TraceEntry(key=trace_key(out_td.name, oc), tensor_id=out_td.name, coords=oc, linear_index=olin, value=val, sources=sources, formula_zh=f"源坐标=({rec['sy']}, {rec['sx']}) → {out_td.name}{oc}={val}")
            if len(steps) < MAX_ANIMATION_STEPS:
                steps.append(
                    AnimationStep(
                        index=idx,
                        title_zh=f"坐标反推 ({rec['sy']}, {rec['sx']}) → {out_td.name}{oc} = {val}",
                        description_zh=f"反算源空间连续坐标 ({rec['sy']}, {rec['sx']})，对邻域像素加权插值得到 {val}。",
                        formula_latex=rf"(s_y, s_x)=({rec['sy']}, {rec['sx']}) \implies {out_td.name}{oc} = {val}",
                        highlights=hl,
                        writes=[StepWrite(tensor_id=out_td.name, coords=oc, linear_index=olin, value=val, mode="set", group_id="out", label=f"#{idx+1}")],
                        partial_calcs=partials,
                        extra={"sampling_info": {"sy": rec["sy"], "sx": rec["sx"], "neighbors": len(rec["nbrs"])}},
                    )
                )
        return steps, TraceMap(entries=trace_entries), False, "", {"total_steps_estimated": len(records)}

    def explain(self, inputs: list[TensorData], outputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ExplainPayload:
        return ExplainPayload(
            principle_zh=f"{self.zh_name}（{self.op_type}）：{self.summary_zh}",
            formulas_latex=[r"y = \sum_{i,j} w_{ij} \cdot x_{ij},\quad w_{00}=(1-\Delta y)(1-\Delta x)"],
            shape_derivation_zh=f"{[i.shape for i in inputs]} → {outputs[0].shape}",
            dtype_rules_zh=f"输入输出均为 {outputs[0].dtype}",
            param_stats=ParamStats(input_elements=inputs[0].size, output_elements=outputs[0].size, estimated_macs=outputs[0].size * 4),
            code_numpy=f"# {self.op_type} coordinate mapping + bilinear interpolation",
            code_pytorch=f"# F.interpolate / F.grid_sample / torchvision.ops.roi_align",
            code_cpp=f"// {self.op_type} interpolation",
            onnx_doc_url=f"https://onnx.ai/onnx/operators/onnx__{self.op_type}.html",
            deployment_notes_zh="RK3588 / RK1820 提示：Resize(nearest/bilinear) 与 GridSample 的坐标对齐模式 (half_pixel vs align_corners) 务必在导出和 NPU 部署时保持一致，否则会导致检测框/关键点半像素偏移。",
        )


for _img_spec in [
    ("Resize", "图像缩放插值", ["resize", "上采样", "插值", "双线性插值", "最近邻"], "按 scales/sizes 和 coordinate_transformation_mode 执行最近邻或双线性插值缩放。", 19, [
        AttrSchema(name="mode", type="string", default="linear", options=["nearest", "linear"], description_zh="插值方式：nearest 或 linear。"),
        AttrSchema(name="coordinate_transformation_mode", type="string", default="half_pixel", options=["half_pixel", "asymmetric", "align_corners", "pytorch_half_pixel"], description_zh="坐标映射公式。"),
    ]),
    ("Upsample", "上采样（旧版）", ["upsample", "上采样"], "Opset 9 空间上采样算子（新版模型已被 Resize 替代）。", 9, [
        AttrSchema(name="mode", type="string", default="linear", options=["nearest", "linear"], description_zh="插值模式。"),
    ]),
    ("GridSample", "网格重采样", ["gridsample", "网格采样", "双线性采样"], "根据归一化坐标 grid [-1,1] 从输入特征图采样，支持 zeros/border/reflection 边界。", 20, [
        AttrSchema(name="mode", type="string", default="linear", options=["linear", "nearest"], description_zh="采样插值模式（Opset 20+ 为 linear/nearest）。"),
        AttrSchema(name="padding_mode", type="string", default="zeros", options=["zeros", "border", "reflection"], description_zh="越界填充模式。"),
        AttrSchema(name="align_corners", type="int", default=0, options=[0, 1], description_zh="极值 ±1 是否对齐角像素中心。"),
    ]),
    ("RoiAlign", "感兴趣区域对齐", ["roialign", "区域对齐"], "目标检测两阶段模型从特征图提取固定输出尺寸 ROI 特征。", 16, [
        AttrSchema(name="output_height", type="int", default=2, min_value=1, description_zh="输出高度。"),
        AttrSchema(name="output_width", type="int", default=2, min_value=1, description_zh="输出宽度。"),
        AttrSchema(name="mode", type="string", default="avg", options=["avg", "max"], description_zh="bin 内聚合方式。"),
    ]),
    ("AffineGrid", "仿射采样网格生成", ["affinegrid", "仿射网格"], "根据 2D 仿射变换矩阵 theta [N,2,3] 生成供 GridSample 使用的归一化坐标网格。", 20, [
        AttrSchema(name="align_corners", type="int", default=0, options=[0, 1], description_zh="角点对齐模式。"),
    ]),
]:
    register_operator_instance(ImageSamplingOperator(*_img_spec))
