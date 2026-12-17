#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

if [[ -x "${PROJECT_DIR}/.venv/bin/python" ]]; then
  "${PROJECT_DIR}/.venv/bin/python" "${PROJECT_DIR}/packaging/launcher.py" stop >/dev/null 2>&1 || true
fi

rm -f "${HOME}/.local/bin/onnx-lab"
rm -f "${HOME}/.local/bin/onnx-visual-lab"
rm -f "${HOME}/.local/share/applications/onnx-visual-lab.desktop"
rm -f "${HOME}/.local/share/icons/hicolor/scalable/apps/onnx-visual-lab.svg"

if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database "${HOME}/.local/share/applications" >/dev/null 2>&1 || true
fi

echo "✅ 已从本机卸载 ONNX Visual Lab 桌面入口与命令（项目源码保留在 ${PROJECT_DIR}）。"
