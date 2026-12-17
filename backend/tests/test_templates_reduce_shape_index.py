"""ORT parity & validation tests for Reduction, ShapeTransform, and Indexing templates."""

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
    node = helper.make_node(op_type, inputs=in_names, outputs=out_names, **sim.attrs)
    graph = helper.make_graph([node], f"test_{op_type}", in_infos, out_infos)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", sim.opset)], ir_version=10)

    try:
        sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
        ref_outs = sess.run(None, feed)
    except Exception:
        ev = ReferenceEvaluator(model)
        ref_outs = ev.run(None, feed)

    for ours_td, ref_arr in zip(sim.outputs, ref_outs):
        ours_arr = tensor_data_to_ndarray(ours_td)
        assert ours_arr.shape == ref_arr.shape, f"{op_type} shape mismatch: {ours_arr.shape} vs {ref_arr.shape}"
        if ours_td.dtype == "BOOL" or np.issubdtype(ours_arr.dtype, np.integer):
            assert np.array_equal(ours_arr, ref_arr), f"{op_type} mismatch"
        else:
            np.testing.assert_allclose(ours_arr, ref_arr, atol=1e-4, rtol=1e-4, err_msg=f"{op_type} float mismatch")


REDUCE_OPS = [
    "ReduceSum", "ReduceMean", "ReduceMax", "ReduceMin", "ReduceProd",
    "ReduceL1", "ReduceL2", "ReduceLogSum", "ReduceLogSumExp", "ReduceSumSquare",
    "ArgMax", "ArgMin", "CumSum", "CumProd",
]


@pytest.mark.parametrize("op_type", REDUCE_OPS)
def test_reduction_and_scan_ops_ort_parity(op_type):
    op = get_operator(op_type)
    assert op is not None
    sim = op.simulate()
    assert sim.valid, f"{op_type} failed: {sim.errors}"
    assert len(sim.steps) >= 1
    _verify_ort(op_type, sim)


SHAPE_OPS = [
    "Flatten", "Squeeze", "Unsqueeze", "Expand", "Tile", "Shape", "Size",
    "Range", "ConstantOfShape", "EyeLike", "Trilu",
    "Concat", "Split", "Slice", "Pad", "CenterCropPad", "ReverseSequence", "Compress", "OneHot",
]


@pytest.mark.parametrize("op_type", SHAPE_OPS)
def test_shape_transform_ops_ort_parity(op_type):
    op = get_operator(op_type)
    assert op is not None
    sim = op.simulate()
    assert sim.valid, f"{op_type} failed: {sim.errors}"
    assert len(sim.steps) >= 1
    _verify_ort(op_type, sim)


def test_constant_op():
    op = get_operator("Constant")
    sim = op.simulate()
    assert sim.valid and sim.outputs[0].shape == [2, 3]


INDEX_OPS = [
    "Gather", "GatherElements", "GatherND",
    "Scatter", "ScatterElements", "ScatterND",
    "TopK", "NonZero", "Unique",
]


@pytest.mark.parametrize("op_type", INDEX_OPS)
def test_indexing_ops_ort_parity(op_type):
    op = get_operator(op_type)
    assert op is not None
    sim = op.simulate()
    assert sim.valid, f"{op_type} failed: {sim.errors}"
    assert len(sim.steps) >= 1
    _verify_ort(op_type, sim)


def test_gather_and_squeeze_validation_errors():
    g = get_operator("Gather")
    d = ndarray_to_tensor_data("data", np.ones((2, 3), dtype=np.float32), "FLOAT", "input")
    bad_i = ndarray_to_tensor_data("indices", np.array([5], dtype=np.int64), "INT64", "input")
    assert not g.simulate(inputs=[d, bad_i], attrs={"axis": 0}).valid

    sq = get_operator("Squeeze")
    ax = ndarray_to_tensor_data("axes", np.array([1], dtype=np.int64), "INT64", "input")
    assert not sq.simulate(inputs=[d, ax]).valid
