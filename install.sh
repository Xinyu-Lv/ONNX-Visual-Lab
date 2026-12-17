#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${PROJECT_DIR}"

INSTALL_DEV=false
INSTALL_DESKTOP=true

for arg in "$@"; do
  case "${arg}" in
    --dev)
      INSTALL_DEV=true
      ;;
    --no-desktop)
      INSTALL_DESKTOP=false
      ;;
    -h|--help)
      echo "Usage: bash install.sh [--dev] [--no-desktop]"
      echo "  --dev         Also install development/test dependencies (requirements-dev.txt)"
      echo "  --no-desktop  Skip installing ~/.local CLI wrappers and desktop menu entry"
      exit 0
      ;;
    *)
      echo "未知参数: ${arg}（支持: --dev, --no-desktop, -h/--help）" >&2
      exit 1
      ;;
  esac
done

echo "=== [0/4] 检查运行前置条件 (Python 3.10+, Node.js, npm) ==="
if ! command -v python3 >/dev/null 2>&1; then
  echo "错误：未检测到 python3，请先安装 Python 3.10+。" >&2
  exit 1
fi
if ! python3 -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)'; then
  echo "错误：需要 Python 3.10 及以上版本，当前为 $(python3 --version)。" >&2
  exit 1
fi
if ! command -v node >/dev/null 2>&1 || ! command -v npm >/dev/null 2>&1; then
  echo "错误：未检测到 Node.js 或 npm（需要 Node.js 18+ 用于构建前端离线资源）。" >&2
  exit 1
fi

echo "=== [1/4] 创建独立 Python 虚拟环境 (.venv) ==="
if [[ ! -x ".venv/bin/pip" ]]; then
  rm -rf .venv
  if python3 -m venv .venv 2>/dev/null && [[ -x ".venv/bin/pip" ]]; then
    echo "使用 python3 -m venv 创建成功。"
  elif command -v virtualenv >/dev/null 2>&1; then
    rm -rf .venv
    virtualenv -p "$(command -v python3)" .venv
  else
    rm -rf .venv
    echo "错误：系统缺少 python3-venv 或 virtualenv，无法创建独立虚拟环境。" >&2
    echo "Ubuntu/Debian 用户可先运行：sudo apt update && sudo apt install -y python3-venv" >&2
    exit 1
  fi
fi

echo "=== [2/4] 安装后端 Python 依赖 ==="
.venv/bin/python -m pip install --upgrade pip >/dev/null 2>&1 || true
if [[ "${INSTALL_DEV}" == true ]]; then
  .venv/bin/pip install -r requirements-dev.txt
else
  .venv/bin/pip install -r requirements.txt
fi

echo "=== [3/4] 安装前端依赖并构建离线静态资源 ==="
(cd frontend && npm ci --no-audit --no-fund && npm run build)

echo "=== [4/4] 生成内置示例模型 ==="
.venv/bin/python scripts/generate_sample_models.py

if [[ "${INSTALL_DESKTOP}" == true ]]; then
  bash scripts/linux/install_desktop.sh
fi

echo ""
echo "🎉 安装完成！"
if [[ "${INSTALL_DESKTOP}" == true ]]; then
  echo "桌面/命令行启动: onnx-lab （或 onnx-visual-lab）"
fi
echo "命令行前台启动: bash start.sh"
