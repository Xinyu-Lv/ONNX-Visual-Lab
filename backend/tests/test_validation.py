"""Validation tests for illegal shapes, attributes, and error recovery."""

from __future__ import annotations

import numpy as np

from backend.app import operators  # noqa: F401
from backend.app.core.registry import get_operator
from backend.app.core.tensor_utils import ndarray_to_tensor_data


def test_depth_to_space_c6_error_and_c4_recovery():
    op = get_operator("DepthToSpace")
    x6 = ndarray_to_tensor_data("X", np.arange(1, 25, dtype=np.float32).reshape(1, 6, 2, 2), "FLOAT", "input")
    sim_bad = op.simulate(inputs=[x6], attrs={"blocksize": 2, "mode": "DCR"})
    assert not sim_bad.valid
    assert sim_bad.outputs == []
    assert any("C=6" in e.message_zh and "4" in e.message_zh for e in sim_bad.errors)

    # Recover back to C=4
    x4 = ndarray_to_tensor_data("X", np.arange(1, 17, dtype=np.float32).reshape(1, 4, 2, 2), "FLOAT", "input")
    sim_ok = op.simulate(inputs=[x4], attrs={"blocksize": 2, "mode": "DCR"})
    assert sim_ok.valid
    assert sim_ok.outputs[0].shape == [1, 1, 4, 4]


def test_matmul_inner_dim_and_broadcast_mismatch():
    op = get_operator("MatMul")
    a = ndarray_to_tensor_data("A", np.ones((2, 3), dtype=np.float32), "FLOAT", "input")
    b = ndarray_to_tensor_data("B", np.ones((4, 2), dtype=np.float32), "FLOAT", "input")
    sim = op.simulate(inputs=[a, b])
    assert not sim.valid
    assert any("内维不匹配" in e.message_zh for e in sim.errors)

    a3 = ndarray_to_tensor_data("A", np.ones((2, 2, 3), dtype=np.float32), "FLOAT", "input")
    b3 = ndarray_to_tensor_data("B", np.ones((3, 3, 2), dtype=np.float32), "FLOAT", "input")
    sim_b = op.simulate(inputs=[a3, b3])
    assert not sim_b.valid
    assert any("广播" in e.message_zh for e in sim_b.errors)


def test_reshape_count_mismatch_and_multiple_neg1():
    op = get_operator("Reshape")
    d = ndarray_to_tensor_data("data", np.arange(1, 17, dtype=np.float32).reshape(1, 1, 4, 4), "FLOAT", "input")
    bad_shape = ndarray_to_tensor_data("shape", np.array([1, 5, 3], dtype=np.int64), "INT64", "input")
    sim1 = op.simulate(inputs=[d, bad_shape])
    assert not sim1.valid
    assert any("元素总数不一致" in e.message_zh for e in sim1.errors)

    multi_neg1 = ndarray_to_tensor_data("shape", np.array([1, -1, -1], dtype=np.int64), "INT64", "input")
    sim2 = op.simulate(inputs=[d, multi_neg1])
    assert not sim2.valid
    assert any("-1" in e.message_zh for e in sim2.errors)


def test_transpose_invalid_perm():
    op = get_operator("Transpose")
    x = ndarray_to_tensor_data("data", np.ones((2, 3), dtype=np.float32), "FLOAT", "input")

    sim_dup = op.simulate(inputs=[x], attrs={"perm": [0, 0]})
    assert not sim_dup.valid
    assert any("重复" in e.message_zh for e in sim_dup.errors)

    sim_len = op.simulate(inputs=[x], attrs={"perm": [0, 1, 2]})
    assert not sim_len.valid
    assert any("长度" in e.message_zh for e in sim_len.errors)


def test_clip_min_gt_max_and_conv_group_mismatch():
    clip = get_operator("Clip")
    x = ndarray_to_tensor_data("input", np.array([[1.0, 2.0]], dtype=np.float32), "FLOAT", "input")
    mn = ndarray_to_tensor_data("min", np.array(5.0, dtype=np.float32), "FLOAT", "input")
    mx = ndarray_to_tensor_data("max", np.array(-4.0, dtype=np.float32), "FLOAT", "input")
    sim_c = clip.simulate(inputs=[x, mn, mx])
    assert not sim_c.valid
    assert any("大于上限" in e.message_zh for e in sim_c.errors)

    conv = get_operator("Conv")
    cx = ndarray_to_tensor_data("X", np.ones((1, 3, 4, 4), dtype=np.float32), "FLOAT", "input")
    cw = ndarray_to_tensor_data("W", np.ones((2, 3, 3, 3), dtype=np.float32), "FLOAT", "weight")
    sim_conv = conv.simulate(inputs=[cx, cw], attrs={"group": 2})
    assert not sim_conv.valid
