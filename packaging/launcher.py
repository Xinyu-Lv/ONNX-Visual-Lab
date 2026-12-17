#!/usr/bin/env python3
"""Local desktop application launcher & lifecycle manager for ONNX Visual Lab."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VENV_PYTHON = PROJECT_ROOT / ".venv" / "bin" / "python"
CACHE_DIR = Path.home() / ".cache" / "onnx-visual-lab"
PID_FILE = CACHE_DIR / "server.pid"
LOG_FILE = CACHE_DIR / "server.log"
CHROME_PROFILE = CACHE_DIR / "chrome-profile"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = int(os.environ.get("ONNX_VISUAL_LAB_PORT", "8765"))


def is_server_healthy(host: str, port: int, timeout: float = 0.8) -> bool:
    url = f"http://{host}:{port}/api/health"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


def read_pid() -> int | None:
    if not PID_FILE.exists():
        return None
    try:
        pid = int(PID_FILE.read_text().strip())
        os.kill(pid, 0)
        return pid
    except Exception:
        PID_FILE.unlink(missing_ok=True)
        return None


def start_background_server(host: str, port: int) -> bool:
    """Ensure local server is running; return True if newly started, False if reused."""
    if is_server_healthy(host, port):
        return False

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    py_exe = str(VENV_PYTHON if VENV_PYTHON.exists() else sys.executable)
    cmd = [
        py_exe,
        "-m",
        "uvicorn",
        "backend.app.main:app",
        "--host",
        host,
        "--port",
        str(port),
    ]
    log_fp = LOG_FILE.open("ab")
    proc = subprocess.Popen(
        cmd,
        cwd=str(PROJECT_ROOT),
        stdout=log_fp,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    PID_FILE.write_text(str(proc.pid))

    deadline = time.time() + 12.0
    while time.time() < deadline:
        if is_server_healthy(host, port):
            return True
        if proc.poll() is not None:
            raise RuntimeError(f"ONNX Visual Lab 后台服务启动失败，请查看日志：{LOG_FILE}")
        time.sleep(0.2)

    raise RuntimeError(f"等待服务就绪超时 (http://{host}:{port})，请查看日志：{LOG_FILE}")


def stop_server() -> int:
    pid = read_pid()
    if pid is None:
        print("ONNX Visual Lab 后台服务未运行。")
        return 0
    try:
        os.kill(pid, signal.SIGTERM)
        for _ in range(25):
            try:
                os.kill(pid, 0)
                time.sleep(0.1)
            except ProcessLookupError:
                break
        else:
            os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    PID_FILE.unlink(missing_ok=True)
    print(f"已停止 ONNX Visual Lab 服务 (PID {pid})。")
    return 0


def print_status(host: str, port: int) -> int:
    pid = read_pid()
    healthy = is_server_healthy(host, port)
    print(f"地址: http://{host}:{port}")
    print(f"状态: {'运行中 (健康)' if healthy else '未运行'}")
    print(f"PID : {pid if pid else '-'}")
    print(f"日志: {LOG_FILE}")
    return 0 if healthy else 1


def open_app_window(url: str, web_mode: bool = False) -> None:
    if not web_mode:
        for browser in ("google-chrome", "chromium", "chromium-browser", "microsoft-edge"):
            bpath = shutil.which(browser)
            if bpath:
                CHROME_PROFILE.mkdir(parents=True, exist_ok=True)
                subprocess.Popen(
                    [
                        bpath,
                        f"--app={url}",
                        "--class=ONNXVisualLab",
                        f"--user-data-dir={CHROME_PROFILE}",
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    stdin=subprocess.DEVNULL,
                    start_new_session=True,
                )
                return

    opener = shutil.which("xdg-open")
    if opener:
        subprocess.Popen([opener, url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    else:
        print(f"请在本地浏览器打开：{url}")


def resolve_model_path(target: str) -> Path | None:
    """Resolve absolute or relative .onnx model path from the caller's working directory."""
    model_path = Path(target).expanduser().resolve()
    if model_path.is_file():
        return model_path
    return None


def build_launch_url(host: str, port: int, target: str | None = None, lang: str | None = None) -> tuple[str, Path | None, bool]:
    """Build local browser URL with optional ?open_model= and ?lang= query params.

    Returns (url, resolved_path_or_none, target_missing_flag).
    """
    url = f"http://{host}:{port}/"
    query: list[tuple[str, str]] = []
    resolved: Path | None = None
    missing = False

    if target:
        resolved = resolve_model_path(target)
        if resolved is not None:
            query.append(("open_model", str(resolved)))
        else:
            missing = True
    if lang in ("zh-CN", "en"):
        query.append(("lang", lang))

    if query:
        url += "?" + urllib.parse.urlencode(query)
    return url, resolved, missing


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="onnx-lab",
        description="ONNX Visual Lab 本地命令行与桌面启动器 (onnx-lab / onnx-visual-lab)",
    )
    parser.add_argument("target", nargs="?", help="可选：模型路径 (.onnx，支持相对/绝对路径) 或子命令 (status | stop | restart)")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"监听端口（默认 {DEFAULT_PORT}）")
    parser.add_argument("--lang", choices=["zh-CN", "en"], default=None, help="界面初始语言（zh-CN 或 en）")
    parser.add_argument("--web", action="store_true", help="在默认浏览器标签页打开，而不是独立应用窗口")
    parser.add_argument("--server-only", action="store_true", help="仅在前台运行本地服务，不打开窗口")
    args = parser.parse_args(argv)

    host = DEFAULT_HOST
    port = args.port

    if args.target == "stop":
        return stop_server()
    if args.target == "status":
        return print_status(host, port)
    if args.target == "restart":
        stop_server()
        start_background_server(host, port)
        print(f"已重启 ONNX Visual Lab 服务：http://{host}:{port}/")
        return 0

    if args.server_only:
        py_exe = str(VENV_PYTHON if VENV_PYTHON.exists() else sys.executable)
        os.chdir(str(PROJECT_ROOT))
        os.execv(
            py_exe,
            [py_exe, "-m", "uvicorn", "backend.app.main:app", "--host", host, "--port", str(port)],
        )

    started_new = start_background_server(host, port)
    url, resolved, missing = build_launch_url(host, port, target=args.target, lang=args.lang)
    if missing and args.target:
        print(f"警告：找不到模型文件 {args.target}，将以默认算子学习模式打开。", file=sys.stderr)

    open_app_window(url, web_mode=args.web)
    service_msg = "已启动新服务" if started_new else "已复用运行中的本地服务"
    if resolved is not None:
        print(f"ONNX Visual Lab ({service_msg}) -> 打开模型: {resolved}")
    print(f"访问地址：{url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
