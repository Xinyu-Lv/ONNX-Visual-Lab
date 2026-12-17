#!/usr/bin/env python3
"""Standalone PyInstaller entrypoint for ONNX Visual Lab."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import webbrowser

import uvicorn

# Import FastAPI app object directly so PyInstaller bundles all routes & operators cleanly.
from backend.app.main import app


def _wait_and_open_browser(host: str, port: int, url: str, web_mode: bool) -> None:
    health_url = f"http://{host}:{port}/api/health"
    deadline = time.time() + 15.0
    ready = False
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=0.6) as resp:
                if resp.status == 200:
                    ready = True
                    break
        except Exception:
            time.sleep(0.2)
    if not ready:
        return

    if not web_mode:
        cache_profile = Path.home() / ".cache" / "onnx-visual-lab" / "chrome-profile"
        for browser in ("google-chrome", "chromium", "chromium-browser", "microsoft-edge"):
            bpath = shutil.which(browser)
            if bpath:
                try:
                    cache_profile.mkdir(parents=True, exist_ok=True)
                    subprocess.Popen(
                        [bpath, f"--app={url}", "--class=ONNXVisualLab", f"--user-data-dir={cache_profile}"],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        stdin=subprocess.DEVNULL,
                        start_new_session=True,
                    )
                    return
                except Exception:
                    pass
    try:
        webbrowser.open(url)
    except Exception:
        pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="onnx-visual-lab",
        description="ONNX Visual Lab — Standalone Local Operator & Model Graph Visualizer",
    )
    parser.add_argument("model", nargs="?", help="Optional path to a local .onnx file")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--lang", choices=["zh-CN", "en"], default=None, help="Initial UI language")
    parser.add_argument("--web", action="store_true", help="Open in default browser tab instead of app window")
    parser.add_argument("--no-browser", action="store_true", help="Run server without opening a browser window")
    args = parser.parse_args(argv)

    url = f"http://{args.host}:{args.port}/"
    query: list[tuple[str, str]] = []
    if args.model:
        resolved = Path(args.model).expanduser().resolve()
        if resolved.is_file():
            query.append(("open_model", str(resolved)))
        else:
            print(f"Warning: model file not found: {args.model}", file=sys.stderr)
    if args.lang in ("zh-CN", "en"):
        query.append(("lang", args.lang))
    if query:
        url += "?" + urllib.parse.urlencode(query)

    print(f"Starting ONNX Visual Lab at {url}")
    if not args.no_browser:
        threading.Thread(
            target=_wait_and_open_browser,
            args=(args.host, args.port, url, args.web),
            daemon=True,
        ).start()

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
