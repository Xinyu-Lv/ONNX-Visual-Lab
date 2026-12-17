"""ORT parity & validation tests for Matrix, Window/Pool, Quantization, Image Sampling, and Normalization templates."""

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
            assert np.array_equal(ours_arr, ref_arr), f"{op_type} mismatch: {ours_arr} vs {ref_arr}"
        else:
            np.testing.assert_allclose(ours_arr, ref_arr, atol=1e-4, rtol=1e-4, err_msg=f"{op_type} float mismatch")


MATRIX_OPS = ["Gemm", "Einsum", "MatMulInteger", "Det"]
POOL_OPS = ["MaxPool", "AveragePool", "LpPool", "GlobalAveragePool", "GlobalMaxPool", "GlobalLpPool", "ConvInteger"]
QUANT_OPS = ["QuantizeLinear", "DequantizeLinear", "DynamicQuantizeLinear", "QLinearConv", "QLinearMatMul", "CastLike"]
IMG_OPS = ["Resize", "Upsample", "GridSample", "RoiAlign", "AffineGrid"]
NORM_OPS = [
    "BatchNormalization", "LayerNormalization", "InstanceNormalization",
    "GroupNormalization", "RMSNormalization", "LpNormalization", "LRN", "MeanVarianceNormalization",
]


@pytest.mark.parametrize("op_type", MATRIX_OPS + POOL_OPS + QUANT_OPS + IMG_OPS + NORM_OPS)
def test_matrix_pool_quant_img_norm_ort_parity(op_type):
    op = get_operator(op_type)
    assert op is not None
    sim = op.simulate()
    assert sim.valid, f"{op_type} failed: {sim.errors}"
    assert len(sim.steps) >= 1
    _verify_ort(op_type, sim)
