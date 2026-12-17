"""Model inspector tests: sample models, external data, corrupt files, dynamic shapes, and real ALIKED model."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import numpy as np
import onnx
from onnx import TensorProto, helper
import pytest

from backend.app import operators  # noqa: F401
from backend.app.model_inspector.graph_builder import (
    build_graph_payload,
    get_node_detail,
    search_model_nodes,
)
from backend.app.model_inspector.parser import ModelParseError, build_model_summary, parse_onnx_file
from backend.app.model_inspector.shape_engine import run_shape_inference
from backend.app.model_inspector.teaching_adapter import adapt_node_to_teaching

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAMPLES_DIR = PROJECT_ROOT / "sample_models"
_REAL_ALIKED_ENV = os.environ.get("ONNX_LAB_TEST_ALIKED", "").strip()
REAL_ALIKED = Path(_REAL_ALIKED_ENV) if _REAL_ALIKED_ENV else None


def test_teaching_and_multi_node_samples():
    m1 = parse_onnx_file(str(SAMPLES_DIR / "teaching_depth_to_space.onnx"))
    s1 = build_model_summary(m1)
    assert s1.node_count == 1
    assert s1.op_counts == {"DepthToSpace": 1}

    m2 = parse_onnx_file(str(SAMPLES_DIR / "multi_node_upsample_block.onnx"))
    s2 = build_model_summary(m2)
    assert s2.node_count == 13
    assert s2.op_counts["Conv"] == 2

    # Duplicate and unnamed node search produces distinct node_ids
    conv_hits = search_model_nodes(m2, "Conv")
    assert len({h.node_id for h in conv_hits}) >= 3  # 2 Conv + 1 ConvTranspose
    dup_hits = search_model_nodes(m2, "shared_conv")
    assert len(dup_hits) == 2
    assert dup_hits[0].node_id != dup_hits[1].node_id

    # Teach ConvTranspose node from model
    ct_hit = [h for h in conv_hits if h.op_type == "ConvTranspose"][0]
    detail = get_node_detail(m2, ct_hit.node_id)
    assert detail is not None
    teach = adapt_node_to_teaching(detail)
    assert teach.can_teach and teach.can_preserve_semantics and teach.simulation is not None


def test_shape_search_formats(tmp_path):
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 4, 272, 352])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 1, 544, 704])
    node = helper.make_node("DepthToSpace", ["X"], ["Y"], name="d2s_big", blocksize=2, mode="DCR")
    model = helper.make_model(helper.make_graph([node], "shape_search", [x], [y]), opset_imports=[helper.make_opsetid("", 13)])
    p = tmp_path / "shape_test.onnx"
    onnx.save(model, str(p))
    loaded = parse_onnx_file(str(p))

    for q in ("1×4×272×352", "1x4x272x352", "[1,4,272,352]"):
        hits = search_model_nodes(loaded, q)
        assert len(hits) == 1
        assert hits[0].op_type == "DepthToSpace"


def test_external_data_intact_and_missing(tmp_path):
    # Intact external data
    m_ok = parse_onnx_file(str(SAMPLES_DIR / "external_data_demo.onnx"))
    s_ok = build_model_summary(m_ok)
    assert s_ok.missing_external_files == []
    assert "external_data_demo.onnx.data" in s_ok.external_files_loaded

    # Copy only .onnx without .data to tmp_path
    only_onnx = tmp_path / "external_data_demo.onnx"
    shutil.copy(SAMPLES_DIR / "external_data_demo.onnx", only_onnx)
    m_miss = parse_onnx_file(str(only_onnx))
    s_miss = build_model_summary(m_miss)
    assert "external_data_demo.onnx.data" in s_miss.missing_external_files
    assert s_miss.node_count == 1
    gp = build_graph_payload(m_miss)
    assert len(gp.nodes) >= 1


def test_corrupted_file_and_dynamic_shape_override(tmp_path):
    bad = tmp_path / "broken.onnx"
    bad.write_bytes(b"not a valid onnx protobuf payload")
    try:
        parse_onnx_file(str(bad))
        assert False, "Should raise ModelParseError"
    except ModelParseError as exc:
        assert "无法解析" in str(exc)

    # Dynamic shape model: preserve symbolic 'batch' and unknown '?' without fabricating 1
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, ["batch", 4, None, 8])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["batch", 1, None, 16])
    node = helper.make_node("DepthToSpace", ["X"], ["Y"], name="dyn_d2s", blocksize=2)
    model = helper.make_model(helper.make_graph([node], "dyn", [x], [y]), opset_imports=[helper.make_opsetid("", 13)])
    dp = tmp_path / "dyn.onnx"
    onnx.save(model, str(dp))

    loaded = parse_onnx_file(str(dp))
    summ = build_model_summary(loaded)
    assert summ.has_dynamic_shapes
    assert summ.inputs[0].shape == ["batch", 4, "?", 8]

    # Temporary user override re-runs shape inference cleanly
    ok, _, tmap = run_shape_inference(loaded, input_overrides={"X": [2, 4, 6, 8]})
    assert ok
    assert tmap["X"].shape == [2, 4, 6, 8]
    assert tmap["X"].shape_source == "user_override"
    assert tmap["Y"].shape == [2, 1, 12, 16]


def test_real_workspace_aliked_model_if_present():
    if REAL_ALIKED is None or not REAL_ALIKED.exists():
        pytest.skip("Set ONNX_LAB_TEST_ALIKED to run optional large real-model test")
    loaded = parse_onnx_file(str(REAL_ALIKED))
    summ = build_model_summary(loaded)
    assert summ.node_count > 1000
    assert "Conv" in summ.op_counts

    # Default Full Graph mode returns all non-constant nodes without artificial 160-node cropping
    gp_full = build_graph_payload(loaded, hide_constants=True, view_mode="full")
    assert gp_full.view_mode == "full"
    assert gp_full.windowed is False
    assert gp_full.displayed_op_nodes == gp_full.total_nodes - gp_full.constant_nodes
    assert gp_full.displayed_op_nodes > 500

    # Showing constants in Full Graph includes every node in the model
    gp_full_const = build_graph_payload(loaded, hide_constants=False, view_mode="full")
    assert gp_full_const.displayed_op_nodes == gp_full_const.total_nodes

    # Neighborhood mode windows around the focal node with given hops
    gp_nb = build_graph_payload(loaded, hops=2, hide_constants=True, view_mode="neighborhood")
    assert gp_nb.view_mode == "neighborhood"
    assert gp_nb.windowed is True
    assert gp_nb.displayed_op_nodes < gp_full.displayed_op_nodes

    conv_hits = search_model_nodes(loaded, "Conv")
    assert len(conv_hits) >= 50
    detail = get_node_detail(loaded, conv_hits[0].node_id)
    assert detail is not None
    teach = adapt_node_to_teaching(detail)
    assert teach.can_teach and teach.simulation is not None and teach.simulation.valid
