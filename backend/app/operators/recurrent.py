"""Dedicated multi-timestep, multi-gate RNN, LSTM, and GRU operators."""

from __future__ import annotations

from typing import Any
import numpy as np

from ..core.registry import register_operator_instance
from ..core.tensor_utils import (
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


def _sig(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


class RecurrentOperator(BaseOperator):
    def __init__(self, op_type: str):
        self.op_type = op_type

    def metadata(self) -> OperatorMetadata:
        info = {
            "RNN": ("简单循环神经网络", ["rnn", "循环网络"], "按时间步 t=0..S-1 递归更新隐藏状态 H_t = tanh(X_t W^T + H_{t-1} R^T + B)。"),
            "LSTM": ("长短期记忆网络", ["lstm", "长短时记忆"], "严格按 ONNX [i, o, f, c] 门顺序分时间步展示输入门、输出门、遗忘门、候选记忆、细胞状态 C_t 与隐藏状态 H_t。"),
            "GRU": ("门控循环单元", ["gru", "门控循环"], "严格按 ONNX [z, r, h] 门顺序分时间步展示更新门 z_t、重置门 r_t、候选隐状态 h̃_t 与新状态 H_t。"),
        }
        zh, aliases, summ = info[self.op_type]
        schemas = [AttrSchema(name="hidden_size", type="int", default=2, min_value=1, description_zh="隐藏层维度 H。")]
        if self.op_type == "GRU":
            schemas.append(AttrSchema(name="linear_before_reset", type="int", default=0, options=[0, 1], description_zh="1=先线性乘 R 再乘重置门 r_t（PyTorch 风格）。"))
        return OperatorMetadata(
            op_type=self.op_type,
            zh_name=zh,
            aliases=aliases,
            categories=["矩阵", "控制流"],
            summary_zh=summ,
            support_status="demo",
            default_opset=22,
            min_opset=1,
            attr_schemas=schemas,
            presets=[PresetInfo(id="seq3_h2", name_zh="3 时间步小序列 S=3, B=1, I=2, H=2", description_zh=summ)],
            supports_bias=False,
            view_hints={"primary_view": "recurrent_gates", "supports_bidirectional_trace": True},
        )

    def default_inputs(self, preset_id: str | None = None) -> tuple[list[TensorData], dict[str, Any], int]:
        x = np.array([[[1.0, 0.5]], [[0.0, 1.0]], [[-0.5, 0.5]]], dtype=np.float32)  # [S=3, B=1, I=2]
        h_size = 2
        if self.op_type == "RNN":
            w = np.array([[[0.5, -0.5], [0.2, 0.8]]], dtype=np.float32)  # [1, H=2, I=2]
            r = np.array([[[0.4, 0.1], [-0.2, 0.5]]], dtype=np.float32)  # [1, H=2, H=2]
            b = np.zeros((1, 2 * h_size), dtype=np.float32)
            return [
                ndarray_to_tensor_data("X", x, "FLOAT", "input", "输入序列 [seq_len=3, batch=1, input_size=2]"),
                ndarray_to_tensor_data("W", w, "FLOAT", "weight", "输入权重 [1, H, I]"),
                ndarray_to_tensor_data("R", r, "FLOAT", "weight", "循环权重 [1, H, H]"),
                ndarray_to_tensor_data("B", b, "FLOAT", "bias", "偏置 [1, 2*H]"),
            ], {"hidden_size": h_size}, 22

        gates = 4 if self.op_type == "LSTM" else 3
        w = np.ones((1, gates * h_size, 2), dtype=np.float32) * 0.3
        r = np.ones((1, gates * h_size, h_size), dtype=np.float32) * 0.2
        b = np.zeros((1, 2 * gates * h_size), dtype=np.float32)
        attrs: dict[str, Any] = {"hidden_size": h_size}
        if self.op_type == "GRU":
            attrs["linear_before_reset"] = 0
        return [
            ndarray_to_tensor_data("X", x, "FLOAT", "input", "输入序列 [seq_len=3, batch=1, input_size=2]"),
            ndarray_to_tensor_data("W", w, "FLOAT", "weight", f"门权重 [1, {gates}*H, I]"),
            ndarray_to_tensor_data("R", r, "FLOAT", "weight", f"循环门权重 [1, {gates}*H, H]"),
            ndarray_to_tensor_data("B", b, "FLOAT", "bias", f"门偏置 [1, {2*gates}*H]"),
        ], attrs, 22

    def validate(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ValidationResult:
        if len(inputs) < 3:
            return ValidationResult(valid=False, errors=[FieldError(field="inputs", message_zh=f"{self.op_type} 至少需要 X, W, R 三个输入。")])
        x, w, r = inputs[0], inputs[1], inputs[2]
        if len(x.shape) != 3 or len(w.shape) != 3 or len(r.shape) != 3:
            return ValidationResult(valid=False, errors=[FieldError(field="inputs", message_zh=f"{self.op_type} 要求 X/W/R 均为 3D 张量。")])
        h = r.shape[2]
        gates = 4 if self.op_type == "LSTM" else (3 if self.op_type == "GRU" else 1)
        if w.shape[1] != gates * h or r.shape[1] != gates * h:
            return ValidationResult(valid=False, errors=[FieldError(field="inputs.W.shape", message_zh=f"权重第 1 维必须为 {gates}*H={gates*h}。")])
        if w.shape[2] != x.shape[2]:
            return ValidationResult(valid=False, errors=[FieldError(field="inputs.W.shape", message_zh=f"W 输入维 {w.shape[2]} 必须等于 X.shape[2]={x.shape[2]}。")])
        return ValidationResult(valid=True)

    def _run_recurrent(self, inputs: list[TensorData], attrs: dict[str, Any]):
        x = tensor_data_to_ndarray(inputs[0]).astype(np.float64)  # [S, B, I]
        w = tensor_data_to_ndarray(inputs[1]).astype(np.float64)[0]  # [G*H, I]
        r = tensor_data_to_ndarray(inputs[2]).astype(np.float64)[0]  # [G*H, H]
        seq_len, batch, _ = x.shape
        h_size = r.shape[1]
        gates = 4 if self.op_type == "LSTM" else (3 if self.op_type == "GRU" else 1)
        b_full = tensor_data_to_ndarray(inputs[3]).astype(np.float64)[0] if (len(inputs) >= 4 and inputs[3] is not None) else np.zeros((2 * gates * h_size,), dtype=np.float64)
        wb, rb = b_full[: gates * h_size], b_full[gates * h_size :]

        y = np.zeros((seq_len, 1, batch, h_size), dtype=np.float64)
        h_t = np.zeros((batch, h_size), dtype=np.float64)
        c_t = np.zeros((batch, h_size), dtype=np.float64)
        lbr = bool(int(attrs.get("linear_before_reset", 0)))

        step_records: list[dict[str, Any]] = []
        for t in range(seq_len):
            xt = x[t]  # [B, I]
            if self.op_type == "RNN":
                pre = xt @ w.T + h_t @ r.T + wb + rb
                h_t = np.tanh(pre)
                gate_info = [{"name": "H_t (tanh)", "values": [round(float(v), 4) for v in h_t[0]]}]
            elif self.op_type == "LSTM":
                # ONNX gate order: [i, o, f, c]
                raw = xt @ w.T + h_t @ r.T + wb + rb
                i_g = _sig(raw[:, 0:h_size])
                o_g = _sig(raw[:, h_size : 2 * h_size])
                f_g = _sig(raw[:, 2 * h_size : 3 * h_size])
                c_cand = np.tanh(raw[:, 3 * h_size : 4 * h_size])
                c_t = f_g * c_t + i_g * c_cand
                h_t = o_g * np.tanh(c_t)
                gate_info = [
                    {"name": "输入门 i_t", "values": [round(float(v), 4) for v in i_g[0]]},
                    {"name": "遗忘门 f_t", "values": [round(float(v), 4) for v in f_g[0]]},
                    {"name": "候选记忆 c̃_t", "values": [round(float(v), 4) for v in c_cand[0]]},
                    {"name": "输出门 o_t", "values": [round(float(v), 4) for v in o_g[0]]},
                    {"name": "细胞状态 C_t", "values": [round(float(v), 4) for v in c_t[0]]},
                    {"name": "隐藏状态 H_t", "values": [round(float(v), 4) for v in h_t[0]]},
                ]
            else:  # GRU: ONNX gate order [z, r, h]
                xw = xt @ w.T + wb
                hr = h_t @ r.T + rb
                z_g = _sig(xw[:, 0:h_size] + hr[:, 0:h_size])
                r_g = _sig(xw[:, h_size : 2 * h_size] + hr[:, h_size : 2 * h_size])
                if lbr:
                    h_cand = np.tanh(xw[:, 2 * h_size : 3 * h_size] + r_g * hr[:, 2 * h_size : 3 * h_size])
                else:
                    h_cand = np.tanh(xw[:, 2 * h_size : 3 * h_size] + (r_g * h_t) @ r[2 * h_size : 3 * h_size].T + rb[2 * h_size : 3 * h_size])
                h_t = (1.0 - z_g) * h_cand + z_g * h_t
                gate_info = [
                    {"name": "更新门 z_t", "values": [round(float(v), 4) for v in z_g[0]]},
                    {"name": "重置门 r_t", "values": [round(float(v), 4) for v in r_g[0]]},
                    {"name": "候选状态 h̃_t", "values": [round(float(v), 4) for v in h_cand[0]]},
                    {"name": "隐藏状态 H_t", "values": [round(float(v), 4) for v in h_t[0]]},
                ]

            y[t, 0] = h_t
            step_records.append({"t": t, "h_t": h_t.copy(), "c_t": c_t.copy(), "gates": gate_info})

        outs = [
            ndarray_to_tensor_data("Y", y, inputs[0].dtype, "output", "全部时间步输出序列 [S, 1, B, H]"),
            ndarray_to_tensor_data("Y_h", h_t[np.newaxis, :, :], inputs[0].dtype, "output", "末步隐藏状态 [1, B, H]"),
        ]
        if self.op_type == "LSTM":
            outs.append(ndarray_to_tensor_data("Y_c", c_t[np.newaxis, :, :], inputs[0].dtype, "output", "末步细胞状态 [1, B, H]"))
        return outs, step_records

    def infer_shape(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> dict[str, Any]:
        outs, _ = self._run_recurrent(inputs, attrs)
        return {"output_shapes": [o.shape for o in outs], "derivation_zh": f"{self.op_type}: X {inputs[0].shape} → {[o.shape for o in outs]}。"}

    def compute(self, inputs: list[TensorData], attrs: dict[str, Any], opset: int) -> list[TensorData]:
        outs, _ = self._run_recurrent(inputs, attrs)
        return outs

    def generate_steps(self, inputs: list[TensorData], outputs: list[TensorData], attrs: dict[str, Any], opset: int):
        x_td = inputs[0]
        y_td = outputs[0]
        _, recs = self._run_recurrent(inputs, attrs)
        seq_len, batch, in_dim = x_td.shape
        h_dim = y_td.shape[-1]
        steps: list[AnimationStep] = []
        trace_entries: dict[str, TraceEntry] = {}

        for rec in recs:
            t = rec["t"]
            hl: list[StepHighlight] = []
            wr: list[StepWrite] = []
            for bi in range(batch):
                for ii in range(in_dim):
                    xc = [t, bi, ii]
                    hl.append(StepHighlight(tensor_id="X", coords=xc, linear_index=compute_linear_index(xc, x_td.shape), role="input", group_id="g0", label=f"t={t}", value=clean_scalar(tensor_data_to_ndarray(x_td)[tuple(xc)], x_td.dtype)))
                for hi in range(h_dim):
                    yc = [t, 0, bi, hi]
                    yv = clean_scalar(rec["h_t"][bi, hi], y_td.dtype)
                    ylin = compute_linear_index(yc, y_td.shape)
                    hl.append(StepHighlight(tensor_id="Y", coords=yc, linear_index=ylin, role="output", group_id="out", label=f"H{t}", value=yv))
                    wr.append(StepWrite(tensor_id="Y", coords=yc, linear_index=ylin, value=yv, mode="set", group_id="out", label=f"H{t}"))
                    trace_entries[trace_key("Y", yc)] = TraceEntry(key=trace_key("Y", yc), tensor_id="Y", coords=yc, linear_index=ylin, value=yv, formula_zh=f"时间步 t={t} 门控更新得到 Y{yc}={yv}")
                    if t == seq_len - 1:
                        yhc = [0, bi, hi]
                        wr.append(StepWrite(tensor_id="Y_h", coords=yhc, linear_index=compute_linear_index(yhc, outputs[1].shape), value=yv, mode="set", group_id="out", label="末态"))
                        if self.op_type == "LSTM" and len(outputs) >= 3:
                            cv = clean_scalar(rec["c_t"][bi, hi], outputs[2].dtype)
                            wr.append(StepWrite(tensor_id="Y_c", coords=yhc, linear_index=compute_linear_index(yhc, outputs[2].shape), value=cv, mode="set", group_id="g1", label="末细胞"))

            steps.append(
                AnimationStep(
                    index=t,
                    title_zh=f"时间步 t={t}：读取 X[{t}] 并更新门控与隐藏状态",
                    description_zh=f"输入第 {t} 步特征向量，结合上一步状态递推计算各门激活值，输出 Y[{t}]。",
                    formula_latex=r"C_t = f_t \odot C_{t-1} + i_t \odot \tilde{c}_t,\quad H_t = o_t \odot \tanh(C_t)" if self.op_type == "LSTM" else (r"H_t = (1-z_t)\odot \tilde{h}_t + z_t \odot H_{t-1}" if self.op_type == "GRU" else r"H_t = \tanh(X_t W^T + H_{t-1} R^T + B)"),
                    highlights=hl,
                    writes=wr,
                    extra={"gate_values": rec["gates"]},
                )
            )
        return steps, TraceMap(entries=trace_entries), False, "", {"total_steps_estimated": len(steps)}

    def explain(self, inputs: list[TensorData], outputs: list[TensorData], attrs: dict[str, Any], opset: int) -> ExplainPayload:
        return ExplainPayload(
            principle_zh=f"{self.op_type} 沿时间维度 t=0..S-1 顺序递推。ONNX 权重门顺序约定：LSTM 为 [i, o, f, c]（不同于 PyTorch 的 [i, f, g, o]！），GRU 为 [z, r, h]。",
            formulas_latex=[r"H_t = \text{Cell}(X_t, H_{t-1})"],
            shape_derivation_zh=f"X {inputs[0].shape} → {[o.shape for o in outputs]}",
            dtype_rules_zh=f"输入输出均为 {inputs[0].dtype}",
            param_stats=ParamStats(input_elements=inputs[0].size, weight_elements=inputs[1].size + inputs[2].size, output_elements=outputs[0].size),
            code_numpy=f"# Time-step loop for {self.op_type}",
            code_pytorch=f"# torch.nn.{self.op_type}(input_size, hidden_size)",
            code_cpp=f"// unrolled sequence loop {self.op_type}",
            onnx_doc_url=f"https://onnx.ai/onnx/operators/onnx__{self.op_type}.html",
            deployment_notes_zh="端侧部署提示：循环网络存在跨时间步串行依赖；导出 ONNX 时常被展开或要求固定最大 sequence_length，请注意 LSTM/GRU 的门权重排列顺序转换。",
        )


for _rnn_op in ("RNN", "LSTM", "GRU"):
    register_operator_instance(RecurrentOperator(_rnn_op))
