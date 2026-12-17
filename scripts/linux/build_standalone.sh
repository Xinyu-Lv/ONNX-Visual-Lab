#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${PROJECT_DIR}"

VERSION="${1:-v0.1.0}"
ARCH="$(uname -m)"
OUT_RELEASE_DIR="/tmp/onnx-visual-lab-release"
BUILD_VENV="/tmp/onnx_lab_build_venv"
PYI_WORK="/tmp/onnx_lab_pyinstaller_out"
PKG_NAME="ONNX-Visual-Lab-${VERSION}-linux-${ARCH}"

echo "=== [1/5] Ensuring frontend offline dist exists ==="
if [[ ! -f "${PROJECT_DIR}/frontend/dist/index.html" ]]; then
  (cd "${PROJECT_DIR}/frontend" && npm ci --no-audit --no-fund && npm run build)
fi

echo "=== [2/5] Preparing clean PyInstaller build venv (${BUILD_VENV}) ==="
rm -rf "${BUILD_VENV}" "${PYI_WORK}"
if python3 -m venv "${BUILD_VENV}" 2>/dev/null && [[ -x "${BUILD_VENV}/bin/pip" ]]; then
  :
elif command -v virtualenv >/dev/null 2>&1; then
  rm -rf "${BUILD_VENV}"
  virtualenv -p "$(command -v python3)" "${BUILD_VENV}"
else
  echo "Error: python3-venv or virtualenv is required to create isolated build env." >&2
  exit 1
fi

"${BUILD_VENV}/bin/pip" install -q --upgrade pip || true
"${BUILD_VENV}/bin/pip" install -q -r requirements.txt pyinstaller

echo "=== [3/5] Building standalone PyInstaller bundle ==="
mkdir -p "${PYI_WORK}/dist" "${PYI_WORK}/build" "${PYI_WORK}/spec"
"${BUILD_VENV}/bin/pyinstaller" \
  --onedir \
  --noconfirm \
  --clean \
  --name onnx-visual-lab \
  --distpath "${PYI_WORK}/dist" \
  --workpath "${PYI_WORK}/build" \
  --specpath "${PYI_WORK}/spec" \
  --paths "${PROJECT_DIR}" \
  --add-data "${PROJECT_DIR}/frontend/dist:frontend/dist" \
  --add-data "${PROJECT_DIR}/third_party/netron:third_party/netron" \
  --add-data "${PROJECT_DIR}/sample_models:sample_models" \
  --add-data "${PROJECT_DIR}/LICENSE:." \
  --add-data "${PROJECT_DIR}/THIRD_PARTY_NOTICES.md:." \
  --collect-data onnx \
  --hidden-import uvicorn.logging \
  --hidden-import uvicorn.loops.auto \
  --hidden-import uvicorn.protocols.http.auto \
  --hidden-import uvicorn.protocols.http.h11_impl \
  --hidden-import uvicorn.protocols.websockets.auto \
  --hidden-import uvicorn.lifespan.on \
  "${PROJECT_DIR}/packaging/standalone_entry.py"

echo "=== [4/5] Adding quick-start README inside bundle & creating tarball ==="
BUNDLE_DIR="${PYI_WORK}/dist/onnx-visual-lab"
cat > "${BUNDLE_DIR}/README_LINUX.txt" <<EOF
ONNX Visual Lab (${VERSION}, Linux ${ARCH}) - Standalone Portable Build
========================================================================

Zero Python or Node.js installation required.

Usage:
  ./onnx-visual-lab                    # Start app and open local UI (http://127.0.0.1:8765)
  ./onnx-visual-lab /path/to/model.onnx
  ./onnx-visual-lab --lang en
  ./onnx-visual-lab --port 8766
  ./onnx-visual-lab --no-browser       # Headless server only

Built on Ubuntu 22.04 (${ARCH}). Works out of the box on glibc >= 2.35 Linux systems.
License: MIT (see _internal/LICENSE and _internal/THIRD_PARTY_NOTICES.md)
EOF

mkdir -p "${OUT_RELEASE_DIR}"
rm -f "${OUT_RELEASE_DIR}/${PKG_NAME}.tar.gz" "${OUT_RELEASE_DIR}/SHA256SUMS.txt"
tar -C "${PYI_WORK}/dist" -czf "${OUT_RELEASE_DIR}/${PKG_NAME}.tar.gz" onnx-visual-lab
(cd "${OUT_RELEASE_DIR}" && sha256sum "${PKG_NAME}.tar.gz" > SHA256SUMS.txt)

echo "=== [5/5] Cleaning temporary build workspace ==="
rm -rf "${BUILD_VENV}" "${PYI_WORK}"

echo ""
echo "✅ Standalone package built:"
ls -lh "${OUT_RELEASE_DIR}/${PKG_NAME}.tar.gz"
cat "${OUT_RELEASE_DIR}/SHA256SUMS.txt"
