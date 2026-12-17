"""ORT parity & multi-stage verification for dedicated complex operators."""

from __future__ import annotations

import numpy as np
import onnx
from onnx import helper
from onnx.reference import ReferenceEvaluator
import onnxruntime as ort
import pytest

from backend.app import operators  # noqa: F401
from backend.app.core.registry import get_operator
from backend.app.core.tensor_utils import STR_TO_ONNX_ELEM_TYPE, np_dtype_of, tensor_data_to_ndarray


def _verify_ort(op_type: str, sim):
    in_infos = []
    feed = {}
    in_names = []
    for td in sim.inputs:
        et = STR_TO_ONNX_ELEM_TYPE[td.dtype]
        in_infos.append(helper.make_tensor_value_info(td.name, et, td.shape))
        feed[td.name] = tensor_data_to_ndarray(td).astype(np_dtype_of(td.dtype))
        in_names.append(td.name)

    out_names = [o.name for o in sim.outputs]
    out_infos = [helper.make_tensor_value_info(o.name, STR_TO_ONNX_ELEM_TYPE[o.dtype], None) for o in sim.outputs]

    clean_attrs = dict(sim.attrs)
    if op_type == "Attention" and clean_attrs.get("scale", 0.0) == 0.0:
        clean_attrs.pop("scale", None)
    if op_type == "RotaryEmbedding" and clean_attrs.get("rotary_embedding_dim", 0) == 0:
        clean_attrs.pop("rotary_embedding_dim", None)

    node = helper.make_node(op_type, inputs=in_names, outputs=out_names, **clean_attrs)
    graph = helper.make_graph([node], f"test_{op_type}", in_infos, out_infos)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", sim.opset)], ir_version=10)

    try:
        sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
        ref_outs = sess.run(None, feed)
        engine = "ORT"
    except Exception:
        ev = ReferenceEvaluator(model)
        ref_outs = ev.run(None, feed)
        engine = "RefEval"

    for ours_td, ref_arr in zip(sim.outputs, ref_outs):
        ours_arr = tensor_data_to_ndarray(ours_td)
        assert ours_arr.shape == ref_arr.shape, f"{op_type} ({engine}) shape mismatch: {ours_arr.shape} vs {ref_arr.shape}"
        np.testing.assert_allclose(ours_arr, ref_arr, atol=1e-4, rtol=1e-4, err_msg=f"{op_type} ({engine}) mismatch")


@pytest.mark.parametrize("op_type", ["Softmax", "LogSoftmax", "Hardmax"])
def test_softmax_family_multistage_and_ort(op_type):
    op = get_operator(op_type)
    sim = op.simulate()
    assert sim.valid
    assert len(sim.steps) >= 4
    assert "intermediate_tensors" in sim.extra
    _verify_ort(op_type, sim)


@pytest.mark.parametrize("preset_id", ["sdpa_4d", "causal_4d"])
def test_attention_multistage_and_ort(preset_id):
    op = get_operator("Attention")
    sim = op.simulate(preset_id=preset_id)
    assert sim.valid
    assert len(sim.extra.get("intermediate_tensors", [])) == 2  # Scores and Weights
    assert len(sim.steps) > 10
    _verify_ort("Attention", sim)


def test_rotary_embedding_ort():
    op = get_operator("RotaryEmbedding")
    sim = op.simulate()
    assert sim.valid and len(sim.steps) == 4
    _verify_ort("RotaryEmbedding", sim)


@pytest.mark.parametrize("op_type", ["RNN", "LSTM", "GRU"])
def test_recurrent_gates_and_ort(op_type):
    op = get_operator(op_type)
    sim = op.simulate()
    assert sim.valid
    assert len(sim.steps) == 3  # 3 timesteps
    assert "gate_values" in sim.steps[0].extra
    _verify_ort(op_type, sim)


@pytest.mark.parametrize(
    "op_type",
    ["SwiGLU", "HannWindow", "HammingWindow", "BlackmanWindow", "NegativeLogLikelihoodLoss", "SoftmaxCrossEntropyLoss", "DFT"],
)
def test_signal_and_loss_ort(op_type):
    op = get_operator(op_type)
    sim = op.simulate()
    assert sim.valid and len(sim.steps) >= 1
    _verify_ort(op_type, sim)
