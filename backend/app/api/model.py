"""ONNX Model Inspector API endpoints."""

from __future__ import annotations

from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any, Literal

from fastapi import APIRouter, File, Header, HTTPException, Query, Response, UploadFile
from pydantic import BaseModel, Field

from ..core.i18n import (
    localize_graph_payload,
    localize_model_summary,
    localize_node_detail,
    localize_teaching_response,
    localize_tensor_detail,
    normalize_lang,
    translate_error_message,
)

from ..model_inspector.graph_builder import (
    build_graph_payload,
    export_onnx_for_netron,
    get_node_detail,
    get_tensor_detail,
    search_model_nodes,
)
from ..model_inspector.parser import (
    ModelParseError,
    build_model_summary,
    close_loaded_model,
    get_loaded_model,
    parse_onnx_file,
)
from ..model_inspector.shape_engine import run_shape_inference
from ..model_inspector.teaching_adapter import adapt_node_to_teaching

router = APIRouter(prefix="/api/model", tags=["model"])

PROJECT_ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[3]))
SAMPLES_DIR = PROJECT_ROOT / "sample_models"
UPLOAD_ROOT = Path(tempfile.gettempdir()) / "onnx_visual_lab_uploads"
UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)


class OpenLocalPathRequest(BaseModel):
    path: str


class InferShapesRequest(BaseModel):
    input_overrides: dict[str, list[int]] = Field(default_factory=dict)


@router.get("/samples")
def list_sample_models():
    samples = []
    if SAMPLES_DIR.exists():
        for p in sorted(SAMPLES_DIR.glob("*.onnx")):
            samples.append(
                {
                    "name": p.stem,
                    "filename": p.name,
                    "size_bytes": p.stat().st_size,
                }
            )
    return {"samples": samples}


@router.post("/open_sample/{sample_name}")
def open_sample_model(
    sample_name: str,
    lang: str | None = Query(default=None),
    x_lang: str | None = Header(default=None),
):
    eff_lang = normalize_lang(lang or x_lang)
    safe_name = Path(sample_name).name
    if not safe_name.endswith(".onnx"):
        safe_name += ".onnx"
    target = SAMPLES_DIR / safe_name
    if not target.exists():
        msg = f"Sample model not found: {safe_name}" if eff_lang == "en" else f"找不到内置示例模型：{safe_name}"
        raise HTTPException(status_code=404, detail=msg)
    try:
        loaded = parse_onnx_file(str(target), filename=target.name)
    except ModelParseError as exc:
        raise HTTPException(status_code=400, detail=translate_error_message(str(exc), eff_lang))
    return localize_model_summary(build_model_summary(loaded).model_dump(), eff_lang)


@router.post("/open_local_path")
def open_local_model(
    req: OpenLocalPathRequest,
    lang: str | None = Query(default=None),
    x_lang: str | None = Header(default=None),
):
    eff_lang = normalize_lang(lang or x_lang)
    p = Path(req.path).expanduser().resolve()
    if not p.exists() or not p.is_file():
        msg = f"Local model file does not exist: {req.path}" if eff_lang == "en" else f"本地模型文件不存在：{req.path}"
        raise HTTPException(status_code=404, detail=msg)
    if p.suffix.lower() != ".onnx":
        msg = f"Only .onnx files are supported, got: {p.name}" if eff_lang == "en" else f"仅支持 .onnx 模型文件，收到：{p.name}"
        raise HTTPException(status_code=400, detail=msg)
    try:
        loaded = parse_onnx_file(str(p), filename=p.name)
        if len(loaded.model_proto.graph.node) <= 500 and not loaded.missing_external_files:
            run_shape_inference(loaded)
    except ModelParseError as exc:
        raise HTTPException(status_code=400, detail=translate_error_message(str(exc), eff_lang))
    return localize_model_summary(build_model_summary(loaded).model_dump(), eff_lang)


@router.post("/upload")
async def upload_model(
    files: list[UploadFile] = File(...),
    lang: str | None = Query(default=None),
    x_lang: str | None = Header(default=None),
):
    eff_lang = normalize_lang(lang or x_lang)
    if not files:
        msg = "Please select at least one .onnx model file." if eff_lang == "en" else "请至少选择一个 .onnx 模型文件。"
        raise HTTPException(status_code=400, detail=msg)

    session_dir = Path(tempfile.mkdtemp(prefix="model_", dir=str(UPLOAD_ROOT)))
    onnx_files: list[Path] = []
    try:
        for uf in files:
            safe_name = Path(uf.filename or "model.onnx").name
            dest = session_dir / safe_name
            with dest.open("wb") as f:
                shutil.copyfileobj(uf.file, f)
            if safe_name.lower().endswith(".onnx"):
                onnx_files.append(dest)
    except Exception as exc:
        msg = f"Failed to read uploaded file: {exc}" if eff_lang == "en" else f"保存上传文件失败：{exc}"
        raise HTTPException(status_code=500, detail=msg)

    if not onnx_files:
        msg = "No .onnx model file found in selection." if eff_lang == "en" else "上传的文件中未找到 .onnx 模型主文件。"
        raise HTTPException(status_code=400, detail=msg)

    main_onnx = onnx_files[0]
    try:
        loaded = parse_onnx_file(str(main_onnx), filename=main_onnx.name)
        if len(loaded.model_proto.graph.node) <= 500 and not loaded.missing_external_files:
            run_shape_inference(loaded)
    except ModelParseError as exc:
        raise HTTPException(status_code=400, detail=translate_error_message(str(exc), eff_lang))
    return localize_model_summary(build_model_summary(loaded).model_dump(), eff_lang)


@router.get("/{model_id}/summary")
def get_summary(
    model_id: str,
    lang: str | None = Query(default=None),
    x_lang: str | None = Header(default=None),
):
    eff_lang = normalize_lang(lang or x_lang)
    loaded = get_loaded_model(model_id)
    if loaded is None:
        msg = "Model session expired; please reopen the model." if eff_lang == "en" else "模型会话不存在或已过期，请重新打开模型。"
        raise HTTPException(status_code=404, detail=msg)
    return localize_model_summary(build_model_summary(loaded).model_dump(), eff_lang)


@router.get("/{model_id}/graph")
def get_graph(
    model_id: str,
    center_node_id: str | None = Query(default=None),
    hops: int = Query(default=3, ge=1, le=500),
    hide_constants: bool = Query(default=True),
    view_mode: Literal["full", "neighborhood"] = Query(default="full"),
    lang: str | None = Query(default=None),
    x_lang: str | None = Header(default=None),
):
    eff_lang = normalize_lang(lang or x_lang)
    loaded = get_loaded_model(model_id)
    if loaded is None:
        msg = "Model session expired; please reopen the model." if eff_lang == "en" else "模型会话不存在或已过期，请重新打开模型。"
        raise HTTPException(status_code=404, detail=msg)
    payload = build_graph_payload(
        loaded,
        center_node_id=center_node_id,
        hops=hops,
        hide_constants=hide_constants,
        view_mode=view_mode,
    )
    return localize_graph_payload(payload.model_dump(), eff_lang)


@router.get("/{model_id}/onnx_graph")
def get_netron_onnx_graph(
    model_id: str,
    view_mode: Literal["full", "neighborhood"] = Query(default="full"),
    center_node_id: str | None = Query(default=None),
    hops: int = Query(default=3, ge=1, le=500),
    hide_constants: bool = Query(default=False),
    lang: str | None = Query(default=None),
    x_lang: str | None = Header(default=None),
):
    eff_lang = normalize_lang(lang or x_lang)
    loaded = get_loaded_model(model_id)
    if loaded is None:
        msg = "Model session expired; please reopen the model." if eff_lang == "en" else "模型会话不存在或已过期，请重新打开模型。"
        raise HTTPException(status_code=404, detail=msg)
    onnx_bytes = export_onnx_for_netron(
        loaded,
        view_mode=view_mode,
        center_node_id=center_node_id,
        hops=hops,
        hide_constants=hide_constants,
    )
    return Response(content=onnx_bytes, media_type="application/octet-stream")


@router.get("/{model_id}/tensor/{tensor_name:path}")
def get_tensor_info(
    model_id: str,
    tensor_name: str,
    lang: str | None = Query(default=None),
    x_lang: str | None = Header(default=None),
):
    eff_lang = normalize_lang(lang or x_lang)
    loaded = get_loaded_model(model_id)
    if loaded is None:
        msg = "Model session not found." if eff_lang == "en" else "模型会话不存在。"
        raise HTTPException(status_code=404, detail=msg)
    detail = get_tensor_detail(loaded, tensor_name)
    if detail is None:
        msg = f"Tensor not found: {tensor_name}" if eff_lang == "en" else f"找不到 Tensor {tensor_name}。"
        raise HTTPException(status_code=404, detail=msg)
    return localize_tensor_detail(detail.model_dump(), eff_lang)


@router.delete("/{model_id}")
def close_model_session(model_id: str):
    closed = close_loaded_model(model_id)
    return {"closed": closed, "model_id": model_id}


@router.get("/{model_id}/search")
def search_nodes(
    model_id: str,
    q: str = Query(default=""),
    lang: str | None = Query(default=None),
    x_lang: str | None = Header(default=None),
):
    eff_lang = normalize_lang(lang or x_lang)
    loaded = get_loaded_model(model_id)
    if loaded is None:
        msg = "Model session not found." if eff_lang == "en" else "模型会话不存在。"
        raise HTTPException(status_code=404, detail=msg)
    hits = search_model_nodes(loaded, q)
    return {
        "query": q,
        "total": len(hits),
        "hits": [h.model_dump() for h in hits],
    }


@router.get("/{model_id}/node/{node_id}")
def get_node(
    model_id: str,
    node_id: str,
    lang: str | None = Query(default=None),
    x_lang: str | None = Header(default=None),
):
    eff_lang = normalize_lang(lang or x_lang)
    loaded = get_loaded_model(model_id)
    if loaded is None:
        msg = "Model session not found." if eff_lang == "en" else "模型会话不存在。"
        raise HTTPException(status_code=404, detail=msg)
    detail = get_node_detail(loaded, node_id)
    if detail is None:
        msg = f"Node not found: {node_id}" if eff_lang == "en" else f"找不到节点 {node_id}。"
        raise HTTPException(status_code=404, detail=msg)
    return localize_node_detail(detail.model_dump(), eff_lang)


@router.post("/{model_id}/infer_shapes")
def infer_shapes(
    model_id: str,
    req: InferShapesRequest,
    lang: str | None = Query(default=None),
    x_lang: str | None = Header(default=None),
):
    eff_lang = normalize_lang(lang or x_lang)
    loaded = get_loaded_model(model_id)
    if loaded is None:
        msg = "Model session not found." if eff_lang == "en" else "模型会话不存在。"
        raise HTTPException(status_code=404, detail=msg)
    ok, msg, _ = run_shape_inference(loaded, input_overrides=req.input_overrides)
    if eff_lang == "en":
        msg = "Static shape inference completed." if ok else f"Static shape inference failed: {msg}"
    return {
        "ok": ok,
        "message_zh": msg,
        "summary": localize_model_summary(build_model_summary(loaded).model_dump(), eff_lang),
    }


@router.post("/{model_id}/node/{node_id}/teach")
def teach_node(
    model_id: str,
    node_id: str,
    lang: str | None = Query(default=None),
    x_lang: str | None = Header(default=None),
):
    eff_lang = normalize_lang(lang or x_lang)
    loaded = get_loaded_model(model_id)
    if loaded is None:
        msg = "Model session not found." if eff_lang == "en" else "模型会话不存在。"
        raise HTTPException(status_code=404, detail=msg)
    detail = get_node_detail(loaded, node_id)
    if detail is None:
        msg = f"Node not found: {node_id}" if eff_lang == "en" else f"找不到节点 {node_id}。"
        raise HTTPException(status_code=404, detail=msg)
    adaptation = adapt_node_to_teaching(detail)
    payload = {
        "node_detail": detail.model_dump(),
        "teaching": adaptation.model_dump(),
    }
    return localize_teaching_response(payload, eff_lang)
