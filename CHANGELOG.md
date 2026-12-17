# Changelog

All notable changes to **ONNX Visual Lab** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [0.1.0] - 2026-12-17

### Added
- **Interactive ONNX Operator Laboratory (165 / 227 Standard Operators)**:
  - Interactive element-by-element execution across all 13 core deep-learning categories (`Conv`, `ConvTranspose`, `DepthToSpace`, `SpaceToDepth`, `Reshape`, `Transpose`, `GridSample`, `Resize`, `BatchNormalization`, `LayerNormalization`, `RMSNormalization`, `Softmax`, `Attention`, `RotaryEmbedding`, `LSTM`, `GRU`, `QuantizeLinear`, unary/binary/variadic/reduction/indexing templates, etc.).
  - Live tensor shape, element value, opset, and attribute editing with instant validation feedback.
  - Bidirectional input/output coordinate tracing (`Sources` / `Targets` highlights), KaTeX mathematical equations, shape derivations, and NumPy / PyTorch / C++ reference code.
- **Unified Animation Playback Engine**:
  - Loop playback enabled by default (1s pause on final step before restarting), **8 synchronized playback speeds** (`0.1×`, `0.25×`, `0.5×`, `0.75×`, `1×`, `1.5×`, `2×`, `4×`), timeline scrubbing, step forward/backward, and keyboard shortcuts (`Space`, `←`, `→`, `↑`, `↓`, `R`, `L`, `Ctrl+K`, `Ctrl+O`).
- **Offline Netron-Powered Model Explorer (`v9.4.0`)**:
  - Locally vendored **Netron `v9.4.0`** (MIT License) with a zero-telemetry offline host (`third_party/netron/oxlab/`) and `NetronAdapter`.
  - **Full Graph** mode (1× zoom focused at top model inputs, inline weights/biases `W`/`B`, edge tensor shapes, minimap) and **Neighborhood** mode (`1`, `2`, `3`, `5`, `10`, `20`, or custom hops).
  - Lightweight ONNX graph export stripping large weight payloads while preserving exact shapes and topology.
  - Fuzzy search across node names, operator types, Chinese/English aliases, tensor names, dtypes, and shapes.
  - Three synchronized inspection tabs in Model mode: **Real Node** (with Params, Weight/Activation Memory, Est. MACs/FLOPs), **Teaching View**, and **Theory & Code**.
- **Local Model Import & CLI**:
  - Drag-and-drop `.onnx` files (including External Data weight files) anywhere onto the window with progress & cancel support.
  - `onnx-lab` / `onnx-visual-lab` CLI launcher supporting relative/absolute paths and reusing running local server instances, plus Ubuntu `.desktop` menu integration.
- **Lossless Bilingual UI (`English` / `简体中文`)**:
  - Live language switching without reloading models, losing selection, or resetting animation progress.
- **Linux Packaging & Standalone Distribution**:
  - One-step Linux setup (`install.sh`), separated runtime (`requirements.txt`) vs dev (`requirements-dev.txt`) dependencies, and PyInstaller standalone Linux `x86_64` packaging (`scripts/linux/build_standalone.sh`).

### Known Limitations
- **Verified OS**: Currently verified on **Linux (`x86_64`, Ubuntu 22.04)**.
- **Windows Support**: Not yet adapted — planned for **`v0.2.0`** (PowerShell setup/start scripts, Windows path/process compatibility, and standalone Windows build).
- **Planned Modules**: `Memory Layout Lab`, `Optimization Lab`, `If`/`Loop`/`Scan` control-flow subgraph drill-in, and Canvas/LOD acceleration for 10,000+ node graphs remain on the roadmap.
