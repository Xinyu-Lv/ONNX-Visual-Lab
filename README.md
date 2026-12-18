<div align="center">
  <img src="./packaging/onnx-visual-lab.svg" alt="ONNX Visual Lab Logo" width="84" />
  <h1>ONNX Visual Lab</h1>
  <p>An interactive local visualization lab for ONNX operators, tensor computation, and computation graph exploration.</p>
  <p><b>English</b> | <a href="./README_CN.md">简体中文</a></p>

  <p>
    <a href="https://github.com/Xinyu-Lv/ONNX-Visual-Lab/releases"><img src="https://img.shields.io/github/v/release/Xinyu-Lv/ONNX-Visual-Lab" alt="Release" /></a>
    <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT" /></a>
    <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg" alt="Python 3.10+" />
    <img src="https://img.shields.io/badge/Platform-Linux%20(Ubuntu)-FCC624.svg" alt="Platform: Linux" />
    <img src="https://img.shields.io/badge/Interactive%20Operators-165%20%2F%20227-10B981.svg" alt="Interactive Operators: 165 / 227" />
  </p>
</div>

---

## Overview

**ONNX Visual Lab** combines a **step-by-step interactive operator laboratory** with an **offline [Netron](https://github.com/lutzroeder/netron)-powered ONNX computation graph explorer**.

Instead of only inspecting static graphs or reading mathematical specs, you can open any local `.onnx` model, click any node in the graph, and immediately observe a semantic, downscaled tensor animation alongside real node shapes, parameters, memory estimates, mathematical formulas, and reference implementations — all **100% locally and offline** (`127.0.0.1`, zero telemetry).

---

## Visual Showcase

### Netron-Powered Model Explorer & Bidirectional Teaching Lab

![ONNX Visual Lab Model Explorer Overview](./assets/overview_model_explorer.png)

### Animated Element-by-Element Operator Execution (`DepthToSpace`)

![DepthToSpace Interactive Animation](./assets/demo_depth_to_space.gif)

<details>
<summary><b>More Live Demos & Interactive Features (ConvTranspose, MatMul, Reshape vs Transpose, Shape Validation, Bilingual UI)</b></summary>

| `ConvTranspose` Scatter-Add Animation | `MatMul` Row × Column Dot Product |
| :---: | :---: |
| ![ConvTranspose Animation](./assets/demo_conv_transpose.gif) | ![MatMul Step Calculation](./assets/op_matmul.png) |

| `Reshape` (Linear Flatten & Refold) | `Transpose` (Axis Permutation & Comparison) |
| :---: | :---: |
| ![Reshape Demo](./assets/op_reshape.png) | ![Transpose Demo](./assets/op_transpose.png) |

| Live Shape & Validation Feedback | Lossless Bilingual UI (`English` / `简体中文`) |
| :---: | :---: |
| ![Interactive Shape Validation](./assets/interactive_shape_edit.png) | ![Chinese UI Overview](./assets/ui_bilingual_zh.png) |

</details>

---

## Core Features

- **Interactive ONNX Operator Laboratory (165 / 227 Standard Ops)**:
  - Covers **100% of all 13 core deep-learning categories** (`Conv`, `ConvTranspose`, `DepthToSpace`, `Reshape`, `Transpose`, `GridSample`, `Resize`, `LayerNormalization`, `BatchNormalization`, `Softmax`, `Attention`, `RotaryEmbedding`, `LSTM`, `GRU`, `QuantizeLinear`, and more).
  - Live editing of tensor **shapes**, **element values**, **opsets**, and **operator attributes** with real-time validation and clear error guidance.
  - Element-by-element animated execution with **bidirectional input/output coordinate tracing** (click any cell to inspect where its value came from or contributed to).
  - **Unified Animation Controls**: default loop playback (1s pause at final step), **8 synchronized speeds** (`0.1×`, `0.25×`, `0.5×`, `0.75×`, `1×`, `1.5×`, `2×`, `4×`) saved in `localStorage`, step-forward/backward, timeline scrubbing, and full keyboard shortcuts.
- **Offline Netron-Powered Model Explorer**:
  - Locally integrates **Netron `v9.4.0`** (MIT License, zero external network calls, zero telemetry) for top-to-bottom DAG layout, Web Worker Dagre rendering, inline weight/bias dimensions (`W 〈32×3×3×3〉`, `B 〈32〉`), edge tensor shapes, and minimap navigation.
  - **Full Graph** mode (default, lands at top model inputs at `1×` zoom) and **Neighborhood** mode (`1`, `2`, `3`, `5`, `10`, `20`, or custom hops around the selected node).
  - Fast fuzzy search across node names, operator types, Chinese/English aliases, tensor names, dtypes, and shapes (`1×4×272×352`, `1x4x272x352`, `[1,4,272,352]`).
- **Bidirectional Graph-to-Lab Linkage**:
  - Deterministic SSA tensor mapping (`output_to_node_id`) accurately links unnamed or duplicate-named ONNX nodes.
  - Selecting any graph node exposes three dedicated panels:
    1. **Real Node**: exact tensor shapes, dtypes, attributes, parameter count, weight/activation memory, and estimated MACs/FLOPs.
    2. **Teaching Mode**: auto-synthesized small tensor case preserving real operator attributes (`strides`, `pads`, `blocksize`, `mode`, etc.).
    3. **Theory & Code**: KaTeX equations, shape derivation rules, NumPy / PyTorch / C++ references, and ONNX documentation links.
- **Seamless Local Model Loading**:
  - Drag and drop `.onnx` files (plus paired External Data weight files) anywhere onto the workspace with progress indicator and cancellation.
  - Built-in `onnx-lab` CLI launcher supporting relative/absolute paths and reusing an already running local server.
- **Lossless Bilingual UI (`English` / `简体中文`)**:
  - Switch languages live from the top toolbar without reloading models, losing selection, resetting viewport position, or interrupting animations.

---

## Supported ONNX Operators

Out of **227** standard ONNX operators cataloged from the local `onnx` schema:
- **165 operators (72.7%)** provide full interactive animations and ORT parity checks across **13 core categories**.
- **62 operators** are currently documentation-only (`Control Flow`: 3 such as `If`/`Loop`/`Scan`; `Traditional ML`: 19; `Other long-tail / sparse / audio`: 40).

<details>
<summary><b>Click to expand operator coverage across all 13 interactive categories (165 / 227)</b></summary>

| Category | Interactive / Total | Representative Interactive Operators |
| :--- | :---: | :--- |
| Basic Math | `38 / 38` | `Abs`, `Acos`, `Add`, `Clip`, `Div`, `Exp`, `Mul`, `Pow`, `Sin`, `Sqrt`, `Sub`, `Sum`, `Where` |
| Activation | `23 / 23` | `Celu`, `Elu`, `Gelu`, `HardSigmoid`, `HardSwish`, `LeakyRelu`, `LogSoftmax`, `PRelu`, `Relu`, `Sigmoid`, `Softmax`, `Swish` |
| Comparison & Logic | `17 / 17` | `And`, `BitShift`, `BitwiseAnd`, `BitwiseNot`, `Equal`, `Greater`, `GreaterOrEqual`, `IsNaN`, `Less`, `Not`, `Or`, `Xor` |
| Shape & Rearrangement | `15 / 15` | `Concat`, `DepthToSpace`, `Expand`, `Flatten`, `Pad`, `Reshape`, `Slice`, `SpaceToDepth`, `Split`, `Squeeze`, `Tile`, `Transpose` |
| Indexing & Scatter | `13 / 13` | `ArgMax`, `ArgMin`, `Compress`, `Gather`, `GatherElements`, `GatherND`, `NonZero`, `OneHot`, `ScatterElements`, `ScatterND`, `TopK` |
| Reduction | `13 / 13` | `CumProd`, `CumSum`, `ReduceL1`, `ReduceL2`, `ReduceLogSum`, `ReduceLogSumExp`, `ReduceMax`, `ReduceMean`, `ReduceMin`, `ReduceProd`, `ReduceSum` |
| Convolution & Pooling | `9 / 9` | `AveragePool`, `Conv`, `ConvInteger`, `ConvTranspose`, `GlobalAveragePool`, `GlobalLpPool`, `GlobalMaxPool`, `LpPool`, `MaxPool` |
| Matrix & Recurrent | `9 / 9` | `Det`, `Einsum`, `GRU`, `Gemm`, `LSTM`, `MatMul`, `MatMulInteger`, `QLinearMatMul`, `RNN` |
| Normalization | `8 / 8` | `BatchNormalization`, `GroupNormalization`, `InstanceNormalization`, `LRN`, `LayerNormalization`, `LpNormalization`, `MeanVarianceNormalization`, `RMSNormalization` |
| Cast & Quantization | `7 / 7` | `Cast`, `CastLike`, `DequantizeLinear`, `DynamicQuantizeLinear`, `QLinearConv`, `QLinearMatMul`, `QuantizeLinear` |
| Shape Computation | `6 / 6` | `Constant`, `ConstantOfShape`, `EyeLike`, `Range`, `Shape`, `Size` |
| Image & Sampling | `5 / 5` | `AffineGrid`, `GridSample`, `Resize`, `RoiAlign`, `Upsample` |
| Transformer | `2 / 2` | `Attention`, `RotaryEmbedding` |

</details>

---

## Supported Platforms

| Platform | Status | Notes |
| :--- | :---: | :--- |
| **Linux (Ubuntu 20.04 / 22.04+)** | **Supported** | Tested end-to-end with `install.sh`, `start.sh`, `onnx-lab` CLI, and `.desktop` launcher |
| **Windows 10 / 11** | Planned (`v0.2.0`) | Not yet adapted (PowerShell scripts & Windows process/path handling on roadmap) |
| **macOS** | Untested | Core web app may run manually, no dedicated packaging yet |

---

## Run with Docker

Docker and Docker Compose let you run ONNX Visual Lab without installing Python or Node.js on the host. From the repository root, build and start the app with:

```bash
docker compose up --build
# Open http://127.0.0.1:8765
```

Press `Ctrl+C` to stop the foreground service, or use `docker compose down`. The Compose configuration binds the service to localhost only.

To run the image directly instead:

```bash
docker build -t onnx-visual-lab .
docker run --rm -p 127.0.0.1:8765:8765 onnx-visual-lab
```

---

## Quick Installation (Linux)

### Prerequisites
- **Python**: `3.10+` (`python3-venv` or `virtualenv`)
- **Node.js & npm**: `Node.js 18+` (for building the bundled frontend UI)

### 1. Clone and Install

```bash
git clone https://github.com/Xinyu-Lv/ONNX-Visual-Lab.git
cd ONNX-Visual-Lab
bash install.sh
```

`install.sh` automatically creates a local `.venv`, installs runtime Python dependencies from `requirements.txt`, builds the offline React frontend into `frontend/dist/`, generates built-in tiny sample models in `sample_models/`, and registers the `onnx-lab` CLI & Ubuntu desktop entry in `~/.local/`.

Optional install flags:
- `bash install.sh --dev` — also install development & test tools (`requirements-dev.txt`, including `pytest`, `httpx`, `onnxruntime`).
- `bash install.sh --no-desktop` — skip registering `~/.local/bin` wrappers and Ubuntu desktop menu entries.

### Uninstall & Cleanup (Linux)

```bash
bash scripts/linux/uninstall_desktop.sh
rm -rf ~/.cache/onnx-visual-lab   # Optional: remove runtime logs, PID file & isolated app profile
```

---

## Troubleshooting (FAQ)

- **`python3-venv` missing on Ubuntu/Debian**: Run `sudo apt update && sudo apt install -y python3-venv` and re-run `bash install.sh`.
- **Port `8765` already in use**: Launch on another port with `PORT=8766 bash start.sh` or `onnx-lab --port 8766`.
- **`onnx-lab: command not found`**: Ensure `~/.local/bin` is in your `PATH` (e.g. `export PATH="$HOME/.local/bin:$PATH"` in `~/.bashrc`), or start with `bash start.sh`.
- **Frontend build fails due to old Node.js**: Upgrade Node.js to `18+` (LTS `20+` recommended).

---

## Quick Start

### Option 1: Launch via `onnx-lab` CLI (Recommended)

```bash
onnx-lab                        # Start local app & open UI
onnx-lab model.onnx             # Open a local model via relative path
onnx-lab /path/to/model.onnx    # Open via absolute path (reuses running background server)
onnx-lab --lang en model.onnx   # Start with English UI (default is zh-CN)
onnx-lab --web                  # Open in default browser tab
onnx-lab status | stop | restart
```

> **Desktop Integration**: On Ubuntu, you can also right-click any `.onnx` file in the file manager and select **Open With → ONNX Visual Lab** (default file associations are never modified).

### Option 2: Foreground Server (`start.sh`)

```bash
bash start.sh
# Open http://127.0.0.1:8765 in your browser
```

---

## Keyboard Shortcuts

Shortcuts automatically pause when focus is inside text inputs or parameter editors:

| Key | Action |
| :--- | :--- |
| `Space` | Play / Pause operator animation |
| `←` / `→` | Step Backward / Step Forward |
| `↑` / `↓` | Increase / Decrease playback speed (`0.1×`–`4×`) |
| `R` | Replay animation from step 1 |
| `L` | Toggle loop playback |
| `Ctrl+K` | Global operator & alias search |
| `Ctrl+O` | Open local `.onnx` model |

---

## Architecture

```mermaid
flowchart TD
    UI["React + TypeScript Frontend (Operator Lab & Model Explorer)"] --> Adapter["NetronAdapter (Unified Graph Interface)"]
    Adapter <-->|"Same-Origin postMessage"| Host["Zero-Telemetry Offline Netron Host (third_party/netron/oxlab)"]
    Host --> Netron["Netron v9.4.0 Core (view.js / onnx.js / dagre Web Worker)"]
    UI <-->|"REST JSON + Lightweight ONNX Export"| API["FastAPI Backend (127.0.0.1:8765)"]
    API --> Inspector["Model Inspector (ONNX Parser, Shape Inference, SSA Node Map)"]
    API --> Ops["165 Interactive Operators & Reusable Templates + ORT Parity"]
```

### Directory Structure

```text
ONNX_Visual_Lab/
├── assets/                       # Screenshots, GIF demos, and visual assets
├── backend/
│   ├── app/
│   │   ├── api/                  # FastAPI routes (catalog, lab, model)
│   │   ├── core/                 # Schema loader, registry, i18n, tensor utils
│   │   ├── model_inspector/      # ONNX parser, shape inference, Netron lightweight export
│   │   └── operators/            # Dedicated complex ops & reusable animation templates
│   └── tests/                    # Pytest & ONNX Runtime numerical parity suite
├── docs/
│   └── ADDING_OPERATORS.md       # Developer guide for adding new interactive operators
├── frontend/                     # React 19 + TypeScript + Vite + KaTeX
│   └── src/adapters/netron/      # NetronAdapter isolating UI from third-party viewer DOM
├── packaging/                    # Local launcher & scalable SVG icon
├── sample_models/                # Lightweight public ONNX teaching models (~20 KB)
├── scripts/
│   ├── generate_sample_models.py # Script to regenerate built-in sample models
│   └── linux/                    # Linux desktop install / uninstall helpers
├── third_party/netron/           # Vendored Netron v9.4.0 (MIT) & offline host
├── install.sh                    # One-step Linux setup script
├── requirements.txt              # Core runtime Python dependencies
├── requirements-dev.txt          # Development & test dependencies
├── start.sh                      # Foreground server entrypoint
├── LICENSE                       # MIT License
└── THIRD_PARTY_NOTICES.md        # Third-party license & attribution notices
```

---

## Development & Testing

```bash
# Run full backend + ONNX Runtime numerical parity test suite
.venv/bin/pytest -q

# Optional: also run tests against a local large model path
ONNX_LAB_TEST_YOLO26S=/path/to/model.onnx .venv/bin/pytest -q

# Type-check and rebuild frontend static bundle
cd frontend && npx tsc --noEmit && npm run build
```

See [docs/ADDING_OPERATORS.md](./docs/ADDING_OPERATORS.md) to extend the interactive operator library.

---

## Roadmap

Planned features not yet implemented (tracked openly and updated as milestones progress):

- **Windows 10/11 Native Support** *(Target: `v0.2.0`)*: PowerShell install/start scripts, Windows path & Unicode handling, and launcher adaptation.
- **Memory Layout Lab**: Interactive visualization of `NCHW` / `NHWC` / `NC1HWC2` / NPU channel-alignment memory layouts.
- **Optimization Lab**: Side-by-side comparison of graph-level equivalent rewrites and deployment cost trade-offs.
- **Control-Flow Subgraph Drill-in**: Interactive inspection inside nested `If` / `Loop` / `Scan` subgraphs.
- **Large-Scale Graph Optimization**: Hierarchical block folding and Canvas/LOD acceleration for 10,000+ node Transformer/LLM graphs.

---

## Contributing

Contributions, bug reports, and new operator visualizations are warmly welcome!

1. Fork the repository and create a feature branch from `main` (e.g., `git switch -c feat/my-operator`).
2. Keep personal model paths, private weights, and `.env` files out of commits.
3. Run `.venv/bin/pytest -q` and `cd frontend && npx tsc --noEmit && npm run build` before opening a Pull Request.

---

## License & Acknowledgments

- **License**: Released under the [MIT License](./LICENSE) (`Copyright (c) 2026 Xinyu Lv`).
- **Netron Integration**: Model graph layout, ONNX schema styling, and SVG rendering in the Model Explorer are powered locally by **[Netron](https://github.com/lutzroeder/netron)** (`v9.4.0`, MIT License, Copyright (c) Lutz Roeder). Original license files and full third-party dependency notices are preserved in [third_party/netron/LICENSE](./third_party/netron/LICENSE) and [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md).
