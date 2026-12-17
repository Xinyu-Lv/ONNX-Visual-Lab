"""FastAPI main application serving API and offline bundled frontend."""

from __future__ import annotations

from pathlib import Path
import sys
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

# Trigger registration of all Phase-1 operators
from . import operators  # noqa: F401
from .api import catalog, lab, model

app = FastAPI(
    title="ONNX Visual Lab",
    description="本地 ONNX 算子动态可视化实验室与模型结构分析工具",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:8765", "http://localhost:8765", "http://127.0.0.1:5173", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(catalog.router)
app.include_router(lab.router)
app.include_router(model.router)


@app.get("/api/health")
def health_check():
    return {"status": "ok", "version": "0.1.0", "app": "ONNX Visual Lab"}


PROJECT_ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[2]))
NETRON_DIR = PROJECT_ROOT / "third_party" / "netron"
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"

if NETRON_DIR.exists():
    app.mount("/netron", StaticFiles(directory=str(NETRON_DIR)), name="netron")

if FRONTEND_DIST.exists() and (FRONTEND_DIST / "index.html").exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.exists() and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(FRONTEND_DIST / "index.html"))
