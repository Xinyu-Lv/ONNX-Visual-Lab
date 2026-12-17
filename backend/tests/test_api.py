"""End-to-end FastAPI TestClient integration tests."""

from __future__ import annotations

from pathlib import Path
from fastapi.testclient import TestClient

from backend.app.main import app

client = TestClient(app)


def test_health_and_catalog():
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    r_cat = client.get("/api/catalog")
    assert r_cat.status_code == 200
    cat_json = r_cat.json()
    assert cat_json["total"] > 100
    assert cat_json["coverage_summary"]["demo_count"] >= 165
    assert cat_json["coverage_summary"]["coverage_pct"] > 80.0

    r_s = client.get("/api/catalog/search", params={"q": "PixelShuffle"})
    assert r_s.status_code == 200
    assert r_s.json()["hits"][0]["operator"]["op_type"] == "DepthToSpace"


def test_lab_endpoints():
    r = client.get("/api/lab/default/DepthToSpace")
    assert r.status_code == 200
    data = r.json()
    assert data["valid"] is True
    assert data["outputs"][0]["shape"] == [1, 1, 4, 4]

    # Modify C=6 -> invalid
    bad_input = data["inputs"][0]
    bad_input["shape"] = [1, 6, 2, 2]
    bad_input["flat"] = list(range(1, 25))
    bad_input["size"] = 24
    r_bad = client.post("/api/lab/simulate", json={"op_type": "DepthToSpace", "attrs": {"blocksize": 2, "mode": "DCR"}, "inputs": [bad_input]})
    assert r_bad.status_code == 200
    assert r_bad.json()["valid"] is False
    assert "C=6" in r_bad.json()["errors"][0]["message_zh"]


def test_model_endpoints():
    r_samples = client.get("/api/model/samples")
    assert r_samples.status_code == 200
    names = {s["name"] for s in r_samples.json()["samples"]}
    assert {"teaching_depth_to_space", "multi_node_upsample_block", "external_data_demo"}.issubset(names)

    r_open = client.post("/api/model/open_sample/multi_node_upsample_block")
    assert r_open.status_code == 200
    mid = r_open.json()["model_id"]

    r_graph = client.get(f"/api/model/{mid}/graph")
    assert r_graph.status_code == 200
    nodes = r_graph.json()["nodes"]
    compute_nodes = [n for n in nodes if not n["is_io"]]
    assert len(compute_nodes) == 13

    r_search = client.get(f"/api/model/{mid}/search", params={"q": "DepthToSpace"})
    assert r_search.status_code == 200
    hit_id = r_search.json()["hits"][0]["node_id"]

    r_teach = client.post(f"/api/model/{mid}/node/{hit_id}/teach")
    assert r_teach.status_code == 200
    assert r_teach.json()["teaching"]["can_teach"] is True
    assert r_teach.json()["teaching"]["simulation"]["valid"] is True

    # Also test open_local_path with sample model
    sample_path = str(Path(__file__).resolve().parents[2] / "sample_models" / "teaching_depth_to_space.onnx")
    r_local = client.post("/api/model/open_local_path", json={"path": sample_path})
    assert r_local.status_code == 200
    assert r_local.json()["node_count"] == 1
