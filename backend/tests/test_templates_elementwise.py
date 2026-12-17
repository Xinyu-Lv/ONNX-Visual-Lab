"""ORT parity & validation tests for Unary, Binary (with broadcast), and Variadic templates."""

from __future__ import annotations

import numpy as np
import onnx
from onnx import helper
from onnx.reference import ReferenceEvaluator
import onnxruntime as ort
import pytest

from backend.app import operators  # noqa: F401
from backend.app.core.registry import get_operator
from backend.app.core.tensor_utils import STR_TO_ONNX_ELEM_TYPE, ndarray_to_tensor_data, np_dtype_of, tensor_data_to_ndarray


def _verify_against_ort_or_ref(op_type: str, sim, out_names: list[str] | None = None):
    in_infos = []
    feed = {}
    in_names = []
    for td in sim.inputs:
        et = STR_TO_ONNX_ELEM_TYPE[td.dtype]
        in_infos.append(helper.make_tensor_value_info(td.name, et, td.shape))
        feed[td.name] = tensor_data_to_ndarray(td).astype(np_dtype_of(td.dtype))
        in_names.append(td.name)

    out_names = out_names or [o.name for o in sim.outputs]
    out_infos = [helper.make_tensor_value_info(o.name, STR_TO_ONNX_ELEM_TYPE[o.dtype], None) for o in sim.outputs]
    node = helper.make_node(op_type, inputs=in_names, outputs=out_names, **sim.attrs)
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
        if ours_td.dtype == "BOOL" or np.issubdtype(ours_arr.dtype, np.integer):
            assert np.array_equal(ours_arr, ref_arr), f"{op_type} ({engine}) exact mismatch"
        else:
            np.testing.assert_allclose(ours_arr, ref_arr, atol=1e-4, rtol=1e-4, err_msg=f"{op_type} ({engine}) float mismatch")
    return engine


UNARY_OPS = [
    "Abs", "Neg", "Sign", "Ceil", "Floor", "Round", "Sqrt", "Reciprocal", "Log", "Erf", "Identity",
    "Sin", "Cos", "Tan", "Asin", "Acos", "Atan", "Sinh", "Cosh", "Asinh", "Acosh", "Atanh",
    "IsNaN", "IsInf", "Relu", "Sigmoid", "Tanh", "LeakyRelu", "Elu", "Selu", "Celu", "Gelu",
    "HardSigmoid", "HardSwish", "Mish", "Softplus", "Softsign", "Swish", "Shrink", "ThresholdedRelu",
    "Not", "BitwiseNot", "Dropout",
]


@pytest.mark.parametrize("op_type", UNARY_OPS)
def test_unary_ops_ort_parity(op_type):
    op = get_operator(op_type)
    assert op is not None
    sim = op.simulate()
    assert sim.valid, f"{op_type} default simulation failed: {sim.errors}"
    assert len(sim.steps) >= 1
    _verify_against_ort_or_ref(op_type, sim)


def test_unary_domain_validation():
    acos = get_operator("Acos")
    bad = ndarray_to_tensor_data("X", np.array([[2.0, 0.0]], dtype=np.float32), "FLOAT", "input")
    sim = acos.simulate(inputs=[bad])
    assert not sim.valid and "[-1, 1]" in sim.errors[0].message_zh

    log_op = get_operator("Log")
    bad_log = ndarray_to_tensor_data("X", np.array([[0.0, 1.0]], dtype=np.float32), "FLOAT", "input")
    sim_l = log_op.simulate(inputs=[bad_log])
    assert not sim_l.valid and "Log" in sim_l.errors[0].message_zh


BINARY_OPS = [
    "Add", "Sub", "Mul", "Div", "Pow", "Mod",
    "Equal", "Greater", "GreaterOrEqual", "Less", "LessOrEqual",
    "And", "Or", "Xor",
    "BitwiseAnd", "BitwiseOr", "BitwiseXor", "BitShift", "PRelu",
]


@pytest.mark.parametrize("op_type", BINARY_OPS)
def test_binary_ops_same_and_broadcast_ort_parity(op_type):
    op = get_operator(op_type)
    assert op is not None
    for preset in ("same_shape", "broadcast"):
        sim = op.simulate(preset_id=preset)
        assert sim.valid, f"{op_type} ({preset}) failed: {sim.errors}"
        assert len(sim.steps) >= 1
        _verify_against_ort_or_ref(op_type, sim)


def test_binary_broadcast_validation_error():
    add = get_operator("Add")
    a = ndarray_to_tensor_data("A", np.ones((2, 3), dtype=np.float32), "FLOAT", "input")
    b = ndarray_to_tensor_data("B", np.ones((2, 4), dtype=np.float32), "FLOAT", "input")
    sim = add.simulate(inputs=[a, b])
    assert not sim.valid and "广播不兼容" in sim.errors[0].message_zh


@pytest.mark.parametrize("op_type", ["Sum", "Mean", "Max", "Min", "Where"])
def test_variadic_ops_ort_parity(op_type):
    op = get_operator(op_type)
    assert op is not None
    sim = op.simulate()
    assert sim.valid
    assert len(sim.steps) == 6
    _verify_against_ort_or_ref(op_type, sim)
