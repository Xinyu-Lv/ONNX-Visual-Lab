"""ONNX Runtime parity tests, exact step/rollback verification, and DepthToSpace trace checks."""

from __future__ import annotations

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
import pytest

from backend.app import operators  # noqa: F401
from backend.app.core.registry import get_operator
from backend.app.core.tensor_utils import STR_TO_ONNX_ELEM_TYPE, ndarray_to_tensor_data, np_dtype_of, tensor_data_to_ndarray


def _run_ort(op_type: str, inputs: list, attrs: dict, opset: int = 19, out_names: list[str] | None = None, out_dtype: str = "FLOAT"):
    in_infos = []
    in_feed = {}
    in_names = []
    for td in inputs:
        elem_t = STR_TO_ONNX_ELEM_TYPE[td.dtype]
        in_infos.append(helper.make_tensor_value_info(td.name, elem_t, td.shape))
        arr = tensor_data_to_ndarray(td).astype(np_dtype_of(td.dtype))
        in_feed[td.name] = arr
        in_names.append(td.name)

    out_names = out_names or ["Y"]
    out_elem_t = STR_TO_ONNX_ELEM_TYPE[out_dtype]
    out_infos = [helper.make_tensor_value_info(n, out_elem_t, None) for n in out_names]
    clean_attrs = {}
    for k, v in attrs.items():
        if op_type == "Cast" and k == "to" and isinstance(v, str):
            clean_attrs[k] = STR_TO_ONNX_ELEM_TYPE[v]
        else:
            clean_attrs[k] = v

    node = helper.make_node(op_type, inputs=in_names, outputs=out_names, **clean_attrs)
    graph = helper.make_graph([node], f"test_{op_type}", in_infos, out_infos)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)], ir_version=8)
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    return sess.run(None, in_feed)


def _replay_written_state(sim, upto_step: int) -> dict[tuple[int, ...], float | int | bool]:
    state: dict[tuple[int, ...], float | int | bool] = {}
    for s in sim.steps[: upto_step + 1]:
        for w in s.writes:
            if w.tensor_id != sim.outputs[0].name:
                continue
            key = tuple(w.coords)
            if w.mode == "accumulate":
                state[key] = round(float(state.get(key, 0)) + float(w.delta or 0), 6)
            else:
                state[key] = w.value
    return state


def test_depth_to_space_dcr_exact_and_trace():
    op = get_operator("DepthToSpace")
    assert op is not None
    sim = op.simulate(preset_id="dcr_4x2x2")
    assert sim.valid
    out = tensor_data_to_ndarray(sim.outputs[0])
    expected = np.array(
        [[[[1, 5, 2, 6], [9, 13, 10, 14], [3, 7, 4, 8], [11, 15, 12, 16]]]],
        dtype=np.float32,
    )
    assert np.array_equal(out, expected)

    # ORT parity
    ort_out = _run_ort("DepthToSpace", sim.inputs, sim.attrs, sim.opset)[0]
    assert np.array_equal(out, ort_out)

    # Bidirectional trace: output channel 0, (2, 1) -> input channel 1, (1, 0), val=7
    entry = sim.trace_map.entries["Y:0,0,2,1"]
    assert entry.value == 7
    assert entry.sources[0].coords == [0, 1, 1, 0]
    assert entry.sources[0].value == 7

    # Intermediate step & rollback verification
    assert len(sim.steps) == 4
    s0 = _replay_written_state(sim, 0)
    assert s0[(0, 0, 0, 0)] == 1 and s0[(0, 0, 0, 1)] == 5 and s0[(0, 0, 1, 0)] == 9 and s0[(0, 0, 1, 1)] == 13
    assert (0, 0, 0, 2) not in s0
    s1 = _replay_written_state(sim, 1)
    assert s1[(0, 0, 0, 2)] == 2 and s1[(0, 0, 1, 3)] == 14
    # Rollback back to step 0
    s0_back = _replay_written_state(sim, 0)
    assert (0, 0, 0, 2) not in s0_back


def test_depth_to_space_dcr_vs_crd_8_channels():
    op = get_operator("DepthToSpace")
    sim_dcr = op.simulate(preset_id="dcr_vs_crd_8", attrs={"mode": "DCR"})
    out_dcr = tensor_data_to_ndarray(sim_dcr.outputs[0])
    assert np.array_equal(out_dcr[0, 0], np.array([[1, 3], [5, 7]], dtype=np.float32))
    assert np.array_equal(out_dcr[0, 1], np.array([[2, 4], [6, 8]], dtype=np.float32))
    assert np.array_equal(out_dcr, _run_ort("DepthToSpace", sim_dcr.inputs, sim_dcr.attrs, sim_dcr.opset)[0])

    sim_crd = op.simulate(preset_id="dcr_vs_crd_8", attrs={"mode": "CRD"})
    out_crd = tensor_data_to_ndarray(sim_crd.outputs[0])
    assert np.array_equal(out_crd[0, 0], np.array([[1, 2], [3, 4]], dtype=np.float32))
    assert np.array_equal(out_crd[0, 1], np.array([[5, 6], [7, 8]], dtype=np.float32))
    assert np.array_equal(out_crd, _run_ort("DepthToSpace", sim_crd.inputs, sim_crd.attrs, sim_crd.opset)[0])


def test_space_to_depth_roundtrip_and_ort():
    op = get_operator("SpaceToDepth")
    sim = op.simulate(preset_id="roundtrip_4x4")
    out = tensor_data_to_ndarray(sim.outputs[0])
    expected_1_to_16 = np.arange(1, 17, dtype=np.float32).reshape(1, 4, 2, 2)
    assert np.array_equal(out, expected_1_to_16)
    assert np.array_equal(out, _run_ort("SpaceToDepth", sim.inputs, sim.attrs, sim.opset)[0])

    sim2 = op.simulate(preset_id="two_ch_2x2")
    assert np.array_equal(tensor_data_to_ndarray(sim2.outputs[0]), _run_ort("SpaceToDepth", sim2.inputs, sim2.attrs, sim2.opset)[0])


@pytest.mark.parametrize("preset_id", ["1x1x4x4_to_1x4x2x2", "reverse_to_1x1x4x4", "auto_infer_neg1_zero"])
def test_reshape_ort_parity_and_steps(preset_id):
    op = get_operator("Reshape")
    sim = op.simulate(preset_id=preset_id)
    assert sim.valid
    out = tensor_data_to_ndarray(sim.outputs[0])
    ort_out = _run_ort("Reshape", sim.inputs, sim.attrs, sim.opset, out_names=["reshaped"])[0]
    assert np.array_equal(out, ort_out)
    # Verify final step writes full output
    final_state = _replay_written_state(sim, len(sim.steps) - 1)
    assert len(final_state) == sim.outputs[0].size
    # Verify midpoint (Phase 1 finished, Phase 2 not started) has empty output
    mid_state = _replay_written_state(sim, (len(sim.steps) // 2) - 1)
    assert len(mid_state) == 0


@pytest.mark.parametrize("preset_id", ["2x3_transpose", "nchw_to_nhwc"])
def test_transpose_ort_parity(preset_id):
    op = get_operator("Transpose")
    sim = op.simulate(preset_id=preset_id)
    assert sim.valid
    out = tensor_data_to_ndarray(sim.outputs[0])
    ort_out = _run_ort("Transpose", sim.inputs, sim.attrs, sim.opset, out_names=["transposed"])[0]
    assert np.array_equal(out, ort_out)


@pytest.mark.parametrize("preset_id", ["single_3x3", "multi_ch_3x3", "pointwise_1x1", "grouped_2", "depthwise_2", "stride_pad_dil"])
def test_conv_ort_parity(preset_id):
    op = get_operator("Conv")
    sim = op.simulate(preset_id=preset_id)
    assert sim.valid
    out = tensor_data_to_ndarray(sim.outputs[0])
    ort_out = _run_ort("Conv", sim.inputs, sim.attrs, sim.opset)[0]
    np.testing.assert_allclose(out, ort_out, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("preset_id", ["default_stride2", "multi_out_stride2", "overlap_stride1_bias"])
def test_conv_transpose_ort_parity_and_accumulation_rollback(preset_id):
    op = get_operator("ConvTranspose")
    sim = op.simulate(preset_id=preset_id)
    assert sim.valid
    out = tensor_data_to_ndarray(sim.outputs[0])
    ort_out = _run_ort("ConvTranspose", sim.inputs, sim.attrs, sim.opset)[0]
    np.testing.assert_allclose(out, ort_out, atol=1e-5, rtol=1e-5)

    # Verify cumulative step replay at final step matches output exactly
    final_state = _replay_written_state(sim, len(sim.steps) - 1)
    for coords, val in final_state.items():
        assert abs(float(val) - float(out[coords])) < 1e-5

    # Verify rollback from step 2 to step 1 on overlap_stride1_bias
    if preset_id == "overlap_stride1_bias":
        s1 = _replay_written_state(sim, 1)
        s2 = _replay_written_state(sim, 2)
        assert s2 != s1
        s1_again = _replay_written_state(sim, 1)
        assert s1 == s1_again


def test_exp_ort_parity():
    op = get_operator("Exp")
    sim = op.simulate()
    out = tensor_data_to_ndarray(sim.outputs[0])
    ort_out = _run_ort("Exp", sim.inputs, sim.attrs, sim.opset, out_names=["output"])[0]
    np.testing.assert_allclose(out, ort_out, atol=1e-5, rtol=1e-5)


def test_clip_ort_parity_full_and_partial_bounds():
    op = get_operator("Clip")
    for preset_id in ("clip_neg4_5", "relu6_0_6"):
        sim = op.simulate(preset_id=preset_id)
        out = tensor_data_to_ndarray(sim.outputs[0])
        ort_out = _run_ort("Clip", sim.inputs, sim.attrs, sim.opset, out_names=["output"])[0]
        np.testing.assert_allclose(out, ort_out, atol=1e-5, rtol=1e-5)

    # Test single bound (only input + min)
    x_td = ndarray_to_tensor_data("input", np.array([[-5.0, 0.0, 6.0]], dtype=np.float32), "FLOAT", "input")
    mn_td = ndarray_to_tensor_data("min", np.array(-1.0, dtype=np.float32), "FLOAT", "input")
    sim_min = op.simulate(inputs=[x_td, mn_td])
    ort_min = _run_ort("Clip", [x_td, mn_td], {}, 13, out_names=["output"])[0]
    np.testing.assert_allclose(tensor_data_to_ndarray(sim_min.outputs[0]), ort_min, atol=1e-5)


@pytest.mark.parametrize("preset_id", ["float_to_int8", "float_to_fp16", "float_to_bool"])
def test_cast_ort_parity(preset_id):
    op = get_operator("Cast")
    sim = op.simulate(preset_id=preset_id)
    out = tensor_data_to_ndarray(sim.outputs[0])
    ort_out = _run_ort("Cast", sim.inputs, sim.attrs, sim.opset, out_names=["output"], out_dtype=sim.outputs[0].dtype)[0]
    if sim.outputs[0].dtype == "FLOAT16":
        np.testing.assert_allclose(out.astype(np.float32), ort_out.astype(np.float32), atol=1e-3)
    else:
        assert np.array_equal(out, ort_out)


@pytest.mark.parametrize("preset_id", ["2d_2x3_3x2", "batched_3d", "broadcast_3d"])
def test_matmul_ort_parity(preset_id):
    op = get_operator("MatMul")
    sim = op.simulate(preset_id=preset_id)
    out = tensor_data_to_ndarray(sim.outputs[0])
    ort_out = _run_ort("MatMul", sim.inputs, sim.attrs, sim.opset)[0]
    np.testing.assert_allclose(out, ort_out, atol=1e-5, rtol=1e-5)
