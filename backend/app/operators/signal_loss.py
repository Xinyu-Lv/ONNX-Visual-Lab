"""Dedicated SwiGLU, Signal Window functions, Loss operators, and 1D DFT."""

from __future__ import annotations

from typing import Any
import numpy as np

from ..core.registry import register_operator_instance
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
    OperatorMetadata,
    ParamStats,
    PresetInfo,
    StepHighlight,
    StepWrite,
    TensorData,
    TraceEntry,
    TraceMap,
    ValidationResult,
)
from .base import BaseOperator


class SignalLossOperator(BaseOperator):
    def __init__(self, op_type: str, zh_name: str, aliases: list[str], categories: list[str], summary_zh: str, default_opset: int, attr_schemas: list[AttrSchema] | None = None):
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
            view_hints={"primary_view": "signal_loss", "supports_bidirectional_trace": True},
        )

    def default_inputs(self, preset_id: str | None = None) -> tuple[list[TensorData], dict[str, Any], int]:
        op = self.op_type
        if op == "SwiGLU":
            a = np.array([[1.0, 2.0, -1.0], [0.5, 3.0, -2.0]], dtype=np.float32)
            b = np.array([[0.0, 1.5, 2.0], [-0.5, 1.0, 4.0]], dtype=np.float32)
            return [
                ndarray_to_tensor_data("A", a, "FLOAT", "input", "门控输入 A"),
                ndarray_to_tensor_data("B", b, "FLOAT", "input", "线性支路 B"),
            ], {"alpha": 1.0}, 28
        if op in ("HannWindow", "HammingWindow", "BlackmanWindow"):
            return [ndarray_to_tensor_data("size", np.array(8, dtype=np.int64), "INT64", "input")], {"periodic": 1}, 17
        if op == "NegativeLogLikelihoodLoss":
            lp = np.array([[-0.2, -2.1, -3.0], [-1.8, -0.3, -2.5]], dtype=np.float32)
            tgt = np.array([0, 1], dtype=np.int64)
            return [ndarray_to_tensor_data("input", lp, "FLOAT", "input"), ndarray_to_tensor_data("target", tgt, "INT64", "input")], {"reduction": "mean"}, 13
        if op == "SoftmaxCrossEntropyLoss":
            logits = np.array([[2.5, 0.5, -1.0], [0.1, 3.0, 0.2]], dtype=np.float32)
            labels = np.array([0, 1], dtype=np.int64)
            return [ndarray_to_tensor_data("scores", logits, "FLOAT", "input"), ndarray_to_tensor_data("labels", labels, "INT64", "input")], {"reduction": "mean"}, 13
        if op == "DFT":
            x = np.array([[[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]]], dtype=np.float32)  # [1, 4, 2] complex
            return [ndarray_to_tensor_data("input", x, "FLOAT", "input")], {"inverse": 0, "onesided": 0, "axis": 1}, 20
        return [], {}, self.default_opset

    def validate(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ValidationResult:
        if self.op_type == "SwiGLU":
            if len(inputs) < 2:
                return ValidationResult(valid=False, errors=[FieldError(field="inputs", message_zh="ONNX SwiGLU 需要 A 和 B 两个同形状同类型输入。")])
            if inputs[0].shape != inputs[1].shape:
                return ValidationResult(valid=False, errors=[FieldError(field="inputs.B.shape", message_zh=f"SwiGLU 要求 A {inputs[0].shape} 与 B {inputs[1].shape} 形状完全一致（不支持广播）。")])
            if inputs[0].dtype != inputs[1].dtype:
                return ValidationResult(valid=False, errors=[FieldError(field="inputs.B.dtype", message_zh="SwiGLU 要求 A 与 B 数据类型一致。")])
        elif self.op_type in ("HannWindow", "HammingWindow", "BlackmanWindow"):
            sz = int(inputs[0].flat[0])
            if sz <= 0:
                return ValidationResult(valid=False, errors=[FieldError(field="inputs.size", message_zh="窗口长度 size 必须大于 0。")])
        elif self.op_type == "DFT":
            if len(inputs[0].shape) < 2 or inputs[0].shape[-1] not in (1, 2):
                return ValidationResult(valid=False, errors=[FieldError(field="inputs.input.shape", message_zh="DFT 最后一维必须为 1（实信号）或 2（实部+虚部）。")])
        return ValidationResult(valid=True)

    def _run(self, inputs: list[TensorData], attrs: dict[str, Any]):
        op = self.op_type
        if op == "SwiGLU":
            a = tensor_data_to_ndarray(inputs[0]).astype(np.float64)
            b = tensor_data_to_ndarray(inputs[1]).astype(np.float64)
            alpha = float(attrs.get("alpha", 1.0))
            swish_a = a / (1.0 + np.exp(-alpha * a))
            y = swish_a * b
            return [ndarray_to_tensor_data("Y", y, inputs[0].dtype, "output")]

        if op in ("HannWindow", "HammingWindow", "BlackmanWindow"):
            n_val = int(inputs[0].flat[0])
            periodic = bool(int(attrs.get("periodic", 1)))
            denom = float(n_val) if periodic else float(max(n_val - 1, 1))
            k = np.arange(n_val, dtype=np.float64)
            if op == "HannWindow":
                y = 0.5 - 0.5 * np.cos(2.0 * np.pi * k / denom)
            elif op == "HammingWindow":
                y = (25.0 / 46.0) - (21.0 / 46.0) * np.cos(2.0 * np.pi * k / denom)
            else:
                y = 0.42 - 0.5 * np.cos(2.0 * np.pi * k / denom) + 0.08 * np.cos(4.0 * np.pi * k / denom)
            if n_val == 1:
                y = np.ones((1,), dtype=np.float64)
            return [ndarray_to_tensor_data("output", y, "FLOAT", "output")]

        if op == "NegativeLogLikelihoodLoss":
            lp = tensor_data_to_ndarray(inputs[0]).astype(np.float64)
            tgt = tensor_data_to_ndarray(inputs[1]).astype(np.int64)
            red = str(attrs.get("reduction", "mean"))
            losses = np.array([-lp[i, tgt[i]] for i in range(lp.shape[0])], dtype=np.float64)
            out = losses if red == "none" else (np.sum(losses) if red == "sum" else np.mean(losses))
            return [ndarray_to_tensor_data("loss", np.asarray(out), inputs[0].dtype, "output")]

        if op == "SoftmaxCrossEntropyLoss":
            logits = tensor_data_to_ndarray(inputs[0]).astype(np.float64)
            labels = tensor_data_to_ndarray(inputs[1]).astype(np.int64)
            red = str(attrs.get("reduction", "mean"))
            m = np.max(logits, axis=1, keepdims=True)
            log_probs = logits - m - np.log(np.sum(np.exp(logits - m), axis=1, keepdims=True))
            losses = np.array([-log_probs[i, labels[i]] for i in range(logits.shape[0])], dtype=np.float64)
            out = losses if red == "none" else (np.sum(losses) if red == "sum" else np.mean(losses))
            return [ndarray_to_tensor_data("output", np.asarray(out), inputs[0].dtype, "output")]

        if op == "DFT":
            x = tensor_data_to_ndarray(inputs[0]).astype(np.float64)
            ax = int(attrs.get("axis", 1))
            if ax < 0:
                ax += x.ndim - 1
            inv = bool(int(attrs.get("inverse", 0)))
            xc = x[..., 0] + 1j * x[..., 1] if x.shape[-1] == 2 else x[..., 0] + 0j
            yc = np.fft.ifft(xc, axis=ax) if inv else np.fft.fft(xc, axis=ax)
            out = np.stack([yc.real, yc.imag], axis=-1)
            return [ndarray_to_tensor_data("output", out, inputs[0].dtype, "output")]

        return []

    def infer_shape(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> dict[str, Any]:
        outs = self._run(inputs, attrs)
        return {"output_shapes": [o.shape for o in outs], "derivation_zh": f"{self.op_type} → {outs[0].shape}。"}

    def compute(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> list[TensorData]:
        return self._run(inputs, attrs)

    def generate_steps(self, inputs: list[TensorData], outputs: list[TensorData], attrs: dict[str, Any], opset: int):
        out_td = outputs[0]
        out_arr = tensor_data_to_ndarray(out_td)
        steps: list[AnimationStep] = []
        trace_entries: dict[str, TraceEntry] = {}

        extra_root: dict[str, Any] = {"total_steps_estimated": out_td.size}
        if self.op_type in ("HannWindow", "HammingWindow", "BlackmanWindow"):
            extra_root["curve_samples"] = [{"x": float(i), "y": round(float(v), 4)} for i, v in enumerate(out_td.flat)]
            extra_root["curve_title"] = f"{self.zh_name} 窗函数波形"

        for lin in range(min(out_td.size, MAX_ANIMATION_STEPS)):
            oc = coords_from_linear(lin, out_td.shape)
            ov = clean_scalar(out_arr[tuple(oc)] if oc else out_arr.item(), out_td.dtype)
            hl = [StepHighlight(tensor_id=out_td.name, coords=oc, linear_index=lin, role="output", group_id="out", label=f"#{lin+1}", value=ov)]
            step_extra: dict[str, Any] = {}
            if self.op_type in ("HannWindow", "HammingWindow", "BlackmanWindow"):
                step_extra["point"] = {"x": float(lin), "y": float(ov)}
            steps.append(
                AnimationStep(
                    index=lin,
                    title_zh=f"{self.zh_name}: 计算 {out_td.name}{oc} = {ov}",
                    description_zh=f"根据 {self.op_type} 数学公式计算输出位置 {oc}，写入 {ov}。",
                    formula_latex=rf"{out_td.name}{oc} = {ov}",
                    highlights=hl,
                    writes=[StepWrite(tensor_id=out_td.name, coords=oc, linear_index=lin, value=ov, mode="set", group_id="out", label=f"#{lin+1}")],
                    extra=step_extra,
                )
            )
        return steps, TraceMap(entries=trace_entries), False, "", extra_root

    def explain(self, inputs: list[TensorData], outputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ExplainPayload:
        return ExplainPayload(
            principle_zh=f"{self.zh_name}（{self.op_type}）：{self.summary_zh}",
            formulas_latex=[r"\text{SwiGLU}(X) = \text{Swish}_\beta(X_0) \odot X_1" if self.op_type == "SwiGLU" else rf"\text{{{self.op_type}}}"],
            shape_derivation_zh=f"{[i.shape for i in inputs]} → {outputs[0].shape}",
            dtype_rules_zh=f"输出类型：{outputs[0].dtype}",
            param_stats=ParamStats(input_elements=sum(i.size for i in inputs), output_elements=outputs[0].size),
            code_numpy=f"# {self.op_type}",
            code_pytorch=f"# {self.op_type}",
            code_cpp=f"// {self.op_type}",
            onnx_doc_url=f"https://onnx.ai/onnx/operators/onnx__{self.op_type}.html",
            deployment_notes_zh="SwiGLU 为现代大语言模型（LLaMA/Qwen）FFN 标准门控激活；信号窗函数与 DFT 多用于语音前处理 STFT 流水线。",
        )


for _sl_spec in [
    ("SwiGLU", "SwiGLU 门控激活", ["swiglu", "门控线性单元"], ["激活", "Transformer 相关"], "接收两个同形状输入 A 与 B，计算 Swish(A, alpha) ⊙ B。", 28, [AttrSchema(name="alpha", type="float", default=1.0, description_zh="Swish 系数 alpha。")]),
    ("HannWindow", "汉宁窗", ["hann", "汉宁窗"], ["基础数学"], "生成长度为 size 的周期/对称 Hann 余弦窗函数。", 17, [AttrSchema(name="periodic", type="int", default=1, options=[0, 1], description_zh="1=周期窗（用于 FFT），0=对称窗。")]),
    ("HammingWindow", "汉明窗", ["hamming", "汉明窗"], ["基础数学"], "生成 0.54 - 0.46*cos(...) 汉明窗。", 17, [AttrSchema(name="periodic", type="int", default=1, options=[0, 1], description_zh="1=周期窗，0=对称窗。")]),
    ("BlackmanWindow", "布莱克曼窗", ["blackman", "布莱克曼窗"], ["基础数学"], "生成三项余弦叠加的 Blackman 低旁瓣窗函数。", 17, [AttrSchema(name="periodic", type="int", default=1, options=[0, 1], description_zh="1=周期窗，0=对称窗。")]),
    ("NegativeLogLikelihoodLoss", "负对数似然损失", ["nllloss"], ["归约"], "按 target 类别下标抽取输入对数概率取反并归约。", 13, [AttrSchema(name="reduction", type="string", default="mean", options=["none", "mean", "sum"], description_zh="损失归约方式。")]),
    ("SoftmaxCrossEntropyLoss", "交叉熵损失", ["crossentropy", "交叉熵"], ["激活", "归约"], "融合 LogSoftmax 与负对数似然计算交叉熵损失。", 13, [AttrSchema(name="reduction", type="string", default="mean", options=["none", "mean", "sum"], description_zh="损失归约方式。")]),
    ("DFT", "离散傅里叶变换", ["dft", "fft", "傅里叶变换"], ["基础数学"], "沿 axis 计算复数/实数一维离散傅里叶变换（或逆变换）。", 20, [AttrSchema(name="inverse", type="int", default=0, options=[0, 1], description_zh="1=IDFT 逆变换。"), AttrSchema(name="axis", type="int", default=1, description_zh="变换轴。")]),
]:
    register_operator_instance(SignalLossOperator(*_sl_spec))
