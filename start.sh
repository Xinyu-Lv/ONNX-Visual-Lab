#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${PORT:-8765}"

cd "${PROJECT_DIR}"
if [[ ! -x ".venv/bin/python" ]]; then
  echo "未检测到 .venv，请先执行 ./install.sh" >&2
  exit 1
fi

echo "启动 ONNX Visual Lab (仅监听本机 127.0.0.1:${PORT})..."
echo "本地访问地址: http://127.0.0.1:${PORT}"
exec .venv/bin/python -m uvicorn backend.app.main:app --host 127.0.0.1 --port "${PORT}"
