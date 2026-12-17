"""Tests for Netron v9.4.0 offline serving, lightweight ONNX export, tensor details, metrics, and 459-node real model."""

from __future__ import annotations

import os
from pathlib import Path
import onnx
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app

client = TestClient(app)
ROOT = Path(__file__).resolve().parents[2]
_REAL_YOLO_ENV = os.environ.get("ONNX_LAB_TEST_YOLO26S", "").strip()
REAL_YOLO26S_459 = Path(_REAL_YOLO_ENV) if _REAL_YOLO_ENV else None


def test_netron_static_assets_served_offline():
    for path in (
        "/netron/LICENSE",
        "/netron/oxlab/viewer.html",
        "/netron/oxlab/oxlab-host.js",
        "/netron/oxlab/oxlab-theme.css",
        "/netron/source/view.js",
        "/netron/source/onnx.js",
        "/netron/source/grapher.js",
        "/netron/source/dagre.js",
        "/netron/source/worker.js",
    ):
        r = client.get(path)
        assert r.status_code == 200, f"Expected 200 for {path}, got {r.status_code}"


def test_netron_onnx_export_full_neighborhood_tensor_and_metrics():
    r_open = client.post("/api/model/open_sample/multi_node_upsample_block")
    assert r_open.status_code == 200
    mid = r_open.json()["model_id"]

    # 1. Graph payload has deterministic output_to_node_id mapping
    r_gp = client.get(f"/api/model/{mid}/graph", params={"view_mode": "full", "hide_constants": "false"})
    assert r_gp.status_code == 200
    gp = r_gp.json()
    assert len(gp["output_to_node_id"]) >= 13

    # 2. Export Full Graph ONNX binary for Netron
    r_bin = client.get(f"/api/model/{mid}/onnx_graph", params={"view_mode": "full", "hide_constants": "false"})
    assert r_bin.status_code == 200
    exported_full = onnx.load_from_string(r_bin.content)
    assert len(exported_full.graph.node) == gp["total_nodes"]

    # 3. Export Neighborhood ONNX binary (hops=2 around ConvTranspose)
    r_hits = client.get(f"/api/model/{mid}/search", params={"q": "转置卷积"})
    assert r_hits.status_code == 200
    ct_hits = [h for h in r_hits.json()["hits"] if h["op_type"] == "ConvTranspose"]
    assert len(ct_hits) >= 1
    ct_id = ct_hits[0]["node_id"]

    r_nb = client.get(
        f"/api/model/{mid}/onnx_graph",
        params={"view_mode": "neighborhood", "center_node_id": ct_id, "hops": 2, "hide_constants": "true"},
    )
    assert r_nb.status_code == 200
    exported_nb = onnx.load_from_string(r_nb.content)
    assert 1 <= len(exported_nb.graph.node) <= gp["total_nodes"]

    # 4. NodeDetailDTO includes exact parameter count & MACs/FLOPs
    r_node = client.get(f"/api/model/{mid}/node/{ct_id}")
    assert r_node.status_code == 200
    nd = r_node.json()
    assert nd["param_count"] > 0
    assert nd["weight_memory_bytes"] > 0
    assert nd["estimated_macs"] is not None and nd["estimated_macs"] > 0
    assert nd["estimated_flops"] is not None and nd["estimated_flops"] >= nd["estimated_macs"]

    # 5. Tensor detail endpoint returns element count, memory, producer/consumers
    out_t = nd["outputs"][0]["name"]
    r_ten = client.get(f"/api/model/{mid}/tensor/{out_t}")
    assert r_ten.status_code == 200
    td = r_ten.json()
    assert td["name"] == out_t
    assert td["element_count"] > 0
    assert td["memory_bytes"] == td["element_count"] * 4
    assert td["producer_node_id"] == ct_id

    # 6. Chinese alias search for DepthToSpace works on model nodes
    d2s_hits = client.get(f"/api/model/{mid}/search", params={"q": "通道转空间"}).json()["hits"]
    assert any(h["op_type"] == "DepthToSpace" for h in d2s_hits)

    # 7. Clean close frees session
    r_del = client.delete(f"/api/model/{mid}")
    assert r_del.status_code == 200
    assert r_del.json()["closed"] is True


def test_real_459_node_yolo26s_netron_export_and_exp_mapping():
    if REAL_YOLO26S_459 is None or not REAL_YOLO26S_459.exists():
        pytest.skip("Set ONNX_LAB_TEST_YOLO26S to run optional 459-node real-model test")
    r_open = client.post("/api/model/open_local_path", json={"path": str(REAL_YOLO26S_459)})
    assert r_open.status_code == 200
    summ = r_open.json()
    assert summ["node_count"] == 459
    mid = summ["model_id"]

    # Lightweight Netron export must be vastly smaller than 47 MB original file
    r_bin = client.get(f"/api/model/{mid}/onnx_graph", params={"view_mode": "full", "hide_constants": "false"})
    assert r_bin.status_code == 200
    assert len(r_bin.content) < 1_000_000
    exported = onnx.load_from_string(r_bin.content)
    assert len(exported.graph.node) == 459

    # Hide standalone Constants collapses them cleanly into initializers without crashing
    r_bin_hc = client.get(f"/api/model/{mid}/onnx_graph", params={"view_mode": "full", "hide_constants": "true"})
    assert r_bin_hc.status_code == 200
    exported_hc = onnx.load_from_string(r_bin_hc.content)
    assert len(exported_hc.graph.node) < 459

    # Search Exp & verify teaching + real node details
    exp_hits = client.get(f"/api/model/{mid}/search", params={"q": "Exp"}).json()["hits"]
    assert len(exp_hits) == 2
    teach_res = client.post(f"/api/model/{mid}/node/{exp_hits[0]['node_id']}/teach").json()
    assert teach_res["node_detail"]["op_type"] == "Exp"
    assert teach_res["teaching"]["can_teach"] is True
    assert teach_res["teaching"]["simulation"]["valid"] is True

    client.delete(f"/api/model/{mid}")
