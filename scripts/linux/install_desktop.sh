#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BIN_DIR="${HOME}/.local/bin"
APP_DIR="${HOME}/.local/share/applications"
ICON_DIR="${HOME}/.local/share/icons/hicolor/scalable/apps"

if [[ ! -x "${PROJECT_DIR}/.venv/bin/python" ]]; then
  echo "错误：未检测到 .venv，请先运行 ./install.sh 完成依赖安装与前端构建。" >&2
  exit 1
fi

if [[ ! -f "${PROJECT_DIR}/frontend/dist/index.html" ]]; then
  echo "正在构建前端离线资源..."
  (cd "${PROJECT_DIR}/frontend" && npm run build)
fi

mkdir -p "${BIN_DIR}" "${APP_DIR}" "${ICON_DIR}"

# 1. Install CLI wrappers in ~/.local/bin/onnx-lab & ~/.local/bin/onnx-visual-lab
for cmd_name in onnx-lab onnx-visual-lab; do
  cat > "${BIN_DIR}/${cmd_name}" <<EOF
#!/usr/bin/env bash
exec "${PROJECT_DIR}/.venv/bin/python" "${PROJECT_DIR}/packaging/launcher.py" "\$@"
EOF
  chmod +x "${BIN_DIR}/${cmd_name}"
done

# 2. Install scalable SVG icon
cp "${PROJECT_DIR}/packaging/onnx-visual-lab.svg" "${ICON_DIR}/onnx-visual-lab.svg"

# 3. Install Ubuntu .desktop launcher (supports right-click "Open With" without changing default .onnx association)
cat > "${APP_DIR}/onnx-visual-lab.desktop" <<EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=ONNX Visual Lab
GenericName=ONNX Operator & Graph Visualizer
GenericName[zh_CN]=ONNX 算子可视化实验室
Comment=Local interactive ONNX operator & computation graph visualizer
Comment[zh_CN]=本地 ONNX 算子动态演示与计算图分析工具
Exec=${BIN_DIR}/onnx-lab %f
Icon=onnx-visual-lab
Terminal=false
Categories=Development;Science;Education;
Keywords=ONNX;DeepLearning;NPU;RKNN;Visualization;
MimeType=application/octet-stream;application/x-onnx;model/onnx;
StartupWMClass=ONNXVisualLab
StartupNotify=true
EOF
chmod +x "${APP_DIR}/onnx-visual-lab.desktop"

if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database "${APP_DIR}" >/dev/null 2>&1 || true
fi
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
  gtk-update-icon-cache -f -t "${HOME}/.local/share/icons/hicolor" >/dev/null 2>&1 || true
fi

echo "✅ 已安装到本地系统："
echo "   命令行启动: ${BIN_DIR}/onnx-lab （兼容别名：${BIN_DIR}/onnx-visual-lab）"
echo "   桌面菜单项: ${APP_DIR}/onnx-visual-lab.desktop（支持文件管理器右键“打开方式”，未修改默认关联）"
echo "   应用图标  : ${ICON_DIR}/onnx-visual-lab.svg"
echo "   常用命令  : onnx-lab [model.onnx] | onnx-lab status | onnx-lab stop | onnx-lab restart"
