"""Tests for Full Graph vs Neighborhood display modes, custom hops, Constant toggle, and bilingual labels."""

from __future__ import annotations

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from fastapi.testclient import TestClient

from backend.app.main import app

client = TestClient(app)


def _make_chain_with_constants_bytes(chain_len: int = 210, const_every: int = 10) -> tuple[bytes, int, int]:
    """Create an ONNX chain of `chain_len` compute nodes + Constant Add nodes (>200 total nodes)."""
    nodes: list[onnx.NodeProto] = []
    cur = "X"
    n_const = 0
    for i in range(chain_len):
        out_name = f"h_{i}" if i < chain_len - 1 else "Y"
        if i % const_every == 0:
            c_out = f"c_{i}"
            c_tensor = numpy_helper.from_array(np.array([0.5], dtype=np.float32))
            nodes.append(helper.make_node("Constant", [], [c_out], name=f"const_{i}", value=c_tensor))
            nodes.append(helper.make_node("Add", [cur, c_out], [out_name], name=f"add_{i}"))
            n_const += 1
        else:
            nodes.append(helper.make_node("Relu", [cur], [out_name], name=f"relu_{i}"))
        cur = out_name

    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 4])
    graph = helper.make_graph(nodes, "large_chain", [x], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    total = len(nodes)
    return model.SerializeToString(), total, n_const


def test_full_graph_no_crop_and_constant_toggle():
    model_bytes, total_nodes, n_const = _make_chain_with_constants_bytes(chain_len=210, const_every=10)
    assert total_nodes > 220

    r_up = client.post(
        "/api/model/upload",
        files=[("files", ("large_chain.onnx", model_bytes, "application/octet-stream"))],
    )
    assert r_up.status_code == 200
    mid = r_up.json()["model_id"]

    # Default GET /graph -> Full Graph mode, no cropping even above 160 nodes!
    r_full_hidden = client.get(f"/api/model/{mid}/graph")
    assert r_full_hidden.status_code == 200
    g_hid = r_full_hidden.json()
    assert g_hid["view_mode"] == "full"
    assert g_hid["windowed"] is False
    assert g_hid["total_nodes"] == total_nodes
    assert g_hid["constant_nodes"] == n_const
    assert g_hid["displayed_op_nodes"] == total_nodes - n_const

    # Show constants -> every single node is included
    r_full_all = client.get(f"/api/model/{mid}/graph", params={"hide_constants": "false"})
    assert r_full_all.status_code == 200
    g_all = r_full_all.json()
    assert g_all["view_mode"] == "full"
    assert g_all["displayed_op_nodes"] == total_nodes


def test_neighborhood_hops_presets_custom_and_bilingual():
    model_bytes, total_nodes, n_const = _make_chain_with_constants_bytes(chain_len=120, const_every=20)
    r_up = client.post(
        "/api/model/upload",
        files=[("files", ("chain120.onnx", model_bytes, "application/octet-stream"))],
    )
    assert r_up.status_code == 200
    mid = r_up.json()["model_id"]

    # Pick a compute node deep inside the chain as center
    hits = client.get(f"/api/model/{mid}/search", params={"q": "relu_61"}).json()["hits"]
    assert len(hits) == 1
    center_id = hits[0]["node_id"]

    # Check preset hops + custom hops=35
    prev_count = 0
    for h in (1, 2, 3, 5, 10, 20, 35):
        r_nb = client.get(
            f"/api/model/{mid}/graph",
            params={"view_mode": "neighborhood", "center_node_id": center_id, "hops": h, "hide_constants": "true"},
        )
        assert r_nb.status_code == 200
        g = r_nb.json()
        assert g["view_mode"] == "neighborhood"
        assert g["windowed"] is True
        assert g["center_node_id"] == center_id
        assert g["hops"] == h
        expected_span = min(1 + 2 * h, total_nodes - n_const)
        assert g["displayed_op_nodes"] == expected_span
        assert g["displayed_op_nodes"] > prev_count
        prev_count = g["displayed_op_nodes"]
        assert "局部邻域模式" in g["window_note_zh"]

    # English localization check
    r_en = client.get(
        f"/api/model/{mid}/graph",
        params={"view_mode": "neighborhood", "center_node_id": center_id, "hops": 5, "lang": "en"},
    )
    assert r_en.status_code == 200
    g_en = r_en.json()
    assert g_en["window_note_zh"].startswith("Neighborhood mode: ±5 hops")
