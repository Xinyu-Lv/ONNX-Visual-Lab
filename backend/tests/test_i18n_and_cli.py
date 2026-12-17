"""Integration and unit tests for Sections 7 (i18n), 8 (Drag-Drop / Upload), and 9 (onnx-lab CLI & .desktop)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import urllib.parse
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from fastapi.testclient import TestClient

from backend.app.main import app

client = TestClient(app)
ROOT = Path(__file__).resolve().parents[2]

_launcher_spec = importlib.util.spec_from_file_location("oxlab_launcher", ROOT / "packaging" / "launcher.py")
assert _launcher_spec and _launcher_spec.loader
launcher = importlib.util.module_from_spec(_launcher_spec)
_launcher_spec.loader.exec_module(launcher)


def _make_simple_onnx_bytes(with_external_data_dir: Path | None = None) -> bytes | tuple[bytes, bytes, str]:
    """Build a small Conv+Relu ONNX model without declared output shapes so shape inference can be verified."""
    x = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 2, 4, 4])
    y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, None)  # intentionally omit shape

    w_arr = np.arange(1 * 2 * 3 * 3, dtype=np.float32).reshape(1, 2, 3, 3) * 0.1
    w_init = numpy_helper.from_array(w_arr, name="W")
    conv = helper.make_node("Conv", ["X", "W"], ["H"], name="conv_0", kernel_shape=[3, 3], pads=[1, 1, 1, 1])
    relu = helper.make_node("Relu", ["H"], ["Y"], name="relu_0")
    graph = helper.make_graph([conv, relu], "test_conv_relu", [x], [y], initializer=[w_init])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])

    if with_external_data_dir is None:
        return model.SerializeToString()

    ext_name = "weights.bin"
    onnx_path = with_external_data_dir / "ext_model.onnx"
    onnx.save_model(
        model,
        str(onnx_path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=ext_name,
        size_threshold=0,
    )
    return onnx_path.read_bytes(), (with_external_data_dir / ext_name).read_bytes(), ext_name


def test_catalog_bilingual_names_and_categories():
    r_zh = client.get("/api/catalog", params={"lang": "zh-CN"})
    assert r_zh.status_code == 200
    ops_zh = {op["op_type"]: op for op in r_zh.json()["operators"]}
    assert ops_zh["Conv"]["zh_name"] == "卷积"
    assert ops_zh["ConvTranspose"]["zh_name"] == "转置卷积"
    assert ops_zh["DepthToSpace"]["zh_name"] == "通道转空间"
    assert ops_zh["GatherElements"]["zh_name"] == "按元素索引取值"

    r_en = client.get("/api/catalog", params={"lang": "en"})
    assert r_en.status_code == 200
    en_json = r_en.json()
    cat_names_en = [c["name"] for c in en_json["categories"]]
    assert "Shape & Reorder" in cat_names_en
    assert "Conv & Pooling" in cat_names_en

    ops_en = {op["op_type"]: op for op in en_json["operators"]}
    assert "Shape & Reorder" in ops_en["DepthToSpace"]["categories"]
    assert "summary_zh" in ops_en["DepthToSpace"] and ops_en["DepthToSpace"]["summary_zh"]
    # English localization should not have CJK chars in translated category labels
    assert all("\u4e00" <= ch <= "\u9fff" for ch in "卷积")
    assert all(not any("\u4e00" <= ch <= "\u9fff" for ch in c) for c in ops_en["DepthToSpace"]["categories"])


def test_mixed_zh_en_search_in_both_languages():
    queries = [
        ("转置卷积", "ConvTranspose"),
        ("DepthToSpace", "DepthToSpace"),
        ("按元素索引", "GatherElements"),
        ("channel", "DepthToSpace"),
    ]
    for lang in ("zh-CN", "en"):
        for q, expected_op in queries:
            r = client.get("/api/catalog/search", params={"q": q, "lang": lang})
            assert r.status_code == 200
            hit_ops = [h["operator"]["op_type"] for h in r.json()["hits"]]
            assert expected_op in hit_ops, f"Expected {expected_op} for q={q!r} lang={lang}, got {hit_ops}"


def test_lab_simulation_i18n_preserves_numerics():
    r_zh = client.get("/api/lab/default/DepthToSpace", params={"lang": "zh-CN"})
    r_en = client.get("/api/lab/default/DepthToSpace", params={"lang": "en"})
    assert r_zh.status_code == 200 and r_en.status_code == 200
    d_zh = r_zh.json()
    d_en = r_en.json()

    assert d_zh["outputs"][0]["flat"] == d_en["outputs"][0]["flat"]
    assert d_zh["steps"][0]["title_zh"] != d_en["steps"][0]["title_zh"]
    assert not any("\u4e00" <= ch <= "\u9fff" for ch in d_en["steps"][0]["title_zh"])
    assert not any("\u4e00" <= ch <= "\u9fff" for ch in d_en["explain"]["shape_derivation_zh"])

    # Invalid input should return localized error messages via X-Lang header without altering math checks
    bad_inputs = d_zh["inputs"].copy()
    bad_inputs[0] = {
        **bad_inputs[0],
        "shape": [1, 6, 2, 2],
        "flat": list(range(1, 25)),
        "data": list(range(1, 25)),
        "size": 24,
    }
    sim_zh = client.post(
        "/api/lab/simulate",
        headers={"X-Lang": "zh-CN"},
        json={"op_type": "DepthToSpace", "opset": d_zh["opset"], "attrs": d_zh["attrs"], "inputs": bad_inputs},
    ).json()
    sim_en = client.post(
        "/api/lab/simulate",
        headers={"X-Lang": "en"},
        json={"op_type": "DepthToSpace", "opset": d_zh["opset"], "attrs": d_zh["attrs"], "inputs": bad_inputs},
    ).json()
    assert sim_zh["valid"] is False and sim_en["valid"] is False
    assert sim_zh["errors"][0]["message_zh"] != sim_en["errors"][0]["message_zh"]


def test_upload_auto_shape_inference_external_data_and_errors(tmp_path: Path):
    # 1. Valid upload with missing output shape -> auto shape inference populates [1, 1, 4, 4]
    onnx_bytes = _make_simple_onnx_bytes()
    assert isinstance(onnx_bytes, bytes)
    r_ok = client.post(
        "/api/model/upload",
        headers={"X-Lang": "en"},
        files=[("files", ("simple_conv_relu.onnx", onnx_bytes, "application/octet-stream"))],
    )
    assert r_ok.status_code == 200
    summary = r_ok.json()
    assert summary["outputs"][0]["shape"] == [1, 1, 4, 4]

    # Localized node detail check
    r_node = client.post(f"/api/model/{summary['model_id']}/node/node_0/teach", headers={"X-Lang": "en"})
    assert r_node.status_code == 200
    assert r_node.json()["node_detail"]["op_type"] == "Conv"

    # 2. Companion External Data upload
    ext_onnx, ext_bin, ext_name = _make_simple_onnx_bytes(with_external_data_dir=tmp_path)
    r_ext = client.post(
        "/api/model/upload",
        files=[
            ("files", ("ext_model.onnx", ext_onnx, "application/octet-stream")),
            ("files", (ext_name, ext_bin, "application/octet-stream")),
        ],
    )
    assert r_ext.status_code == 200
    assert r_ext.json()["outputs"][0]["shape"] == [1, 1, 4, 4]

    # 3. Missing External Data reports missing_external_files and localized warning clearly without crashing
    r_missing_ext = client.post(
        "/api/model/upload",
        headers={"X-Lang": "en"},
        files=[("files", ("ext_model.onnx", ext_onnx, "application/octet-stream"))],
    )
    assert r_missing_ext.status_code == 200
    missing_summary = r_missing_ext.json()
    assert ext_name in missing_summary["missing_external_files"]
    assert len(missing_summary["warnings_zh"]) > 0
    assert any("external" in w.lower() or ext_name in w for w in missing_summary["warnings_zh"])

    # 4. Non-.onnx file and corrupt bytes rejected cleanly with bilingual errors
    r_non = client.post(
        "/api/model/upload",
        headers={"X-Lang": "en"},
        files=[("files", ("notes.txt", b"hello", "text/plain"))],
    )
    assert r_non.status_code == 400

    r_corrupt = client.post(
        "/api/model/upload",
        headers={"X-Lang": "zh-CN"},
        files=[("files", ("broken.onnx", b"not-a-valid-protobuf-model", "application/octet-stream"))],
    )
    assert r_corrupt.status_code == 400


def test_cli_launcher_path_resolution_and_server_reuse(monkeypatch, tmp_path: Path):
    rel_dir = tmp_path / "models"
    rel_dir.mkdir()
    sample = rel_dir / "tiny.onnx"
    sample.write_bytes(b"onnx-placeholder")

    # Relative path resolved cleanly against caller cwd
    monkeypatch.chdir(tmp_path)
    url_rel, resolved_rel, missing_rel = launcher.build_launch_url(
        "127.0.0.1", 8765, target="models/tiny.onnx", lang="en"
    )
    assert not missing_rel
    assert resolved_rel == sample.resolve()
    parsed = urllib.parse.urlparse(url_rel)
    qs = urllib.parse.parse_qs(parsed.query)
    assert qs["open_model"] == [str(sample.resolve())]
    assert qs["lang"] == ["en"]

    # Absolute path also works
    url_abs, resolved_abs, missing_abs = launcher.build_launch_url(
        "127.0.0.1", 8765, target=str(sample.resolve())
    )
    assert not missing_abs
    assert resolved_abs == sample.resolve()
    assert urllib.parse.parse_qs(urllib.parse.urlparse(url_abs).query)["open_model"] == [str(sample.resolve())]

    # Missing file falls back cleanly
    url_miss, resolved_miss, missing_flag = launcher.build_launch_url(
        "127.0.0.1", 8765, target="does_not_exist.onnx"
    )
    assert missing_flag is True
    assert resolved_miss is None
    assert url_miss == "http://127.0.0.1:8765/"

    # Server reuse: if already healthy, start_background_server returns False and never calls Popen
    called = False

    def fake_popen(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("Should not spawn duplicate backend process")

    monkeypatch.setattr(launcher, "is_server_healthy", lambda host, port, timeout=0.8: True)
    monkeypatch.setattr(launcher.subprocess, "Popen", fake_popen)
    started_new = launcher.start_background_server("127.0.0.1", 8765)
    assert started_new is False
    assert called is False


def test_desktop_file_and_cli_installed_without_default_hijack():
    desktop_file = Path.home() / ".local" / "share" / "applications" / "onnx-visual-lab.desktop"
    cli_file = Path.home() / ".local" / "bin" / "onnx-lab"
    assert cli_file.exists() and (cli_file.stat().st_mode & 0o111)
    assert desktop_file.exists()
    content = desktop_file.read_text(encoding="utf-8")
    assert "/onnx-lab %f" in content
    assert "MimeType=" in content
    assert "application/x-onnx" in content

    mimeapps = Path.home() / ".config" / "mimeapps.list"
    if mimeapps.exists():
        text = mimeapps.read_text(encoding="utf-8", errors="ignore")
        assert "onnx-visual-lab.desktop" not in text
