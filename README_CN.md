<div align="center">
  <img src="./packaging/onnx-visual-lab.svg" alt="ONNX Visual Lab Logo" width="84" />
  <h1>ONNX Visual Lab</h1>
  <p>面向 ONNX 算子交互式教学、逐元素动态计算演示与本地计算图分析的可视化实验室。</p>
  <p><a href="./README.md">English</a> | <b>简体中文</b></p>

  <p>
    <a href="https://github.com/Xinyu-Lv/ONNX-Visual-Lab/releases"><img src="https://img.shields.io/github/v/release/Xinyu-Lv/ONNX-Visual-Lab" alt="Release" /></a>
    <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT" /></a>
    <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB.svg" alt="Python 3.10+" />
    <img src="https://img.shields.io/badge/Platform-Linux%20(Ubuntu)-FCC624.svg" alt="Platform: Linux" />
    <img src="https://img.shields.io/badge/Interactive%20Operators-165%20%2F%20227-10B981.svg" alt="Interactive Operators: 165 / 227" />
  </p>
</div>

---

## 项目简介

**ONNX Visual Lab** 将 **交互式算子动态教学实验室** 与 **本地离线 [Netron](https://github.com/lutzroeder/netron) 模型计算图浏览器** 融为一体。

不同于只查看静态网络结构或查阅枯燥文档，你可以直接拖入或命令行打开本地 `.onnx` 模型，点击计算图中的任意节点，即可在保留真实算子属性与参数逻辑的前提下，立即观察缩小尺寸后的逐元素动态计算过程，并同步查看参数量、理论内存占用、MACs/FLOPs、KaTeX 数学公式以及 NumPy/PyTorch/C++ 参考代码。

整个软件 **100% 本地离线运行**（仅监听 `127.0.0.1`，不上传任何模型或权重，无任何外部遥测）。

---

## 界面与功能演示

### Netron 计算图分析与右侧算子实验室联动

![ONNX Visual Lab 中文主界面总览](./assets/ui_bilingual_zh.png)

### `DepthToSpace` 逐元素动态重排演示

![DepthToSpace 动态计算演示](./assets/demo_depth_to_space.gif)

<details>
<summary><b>展开更多真实功能演示（ConvTranspose 动图、MatMul、Reshape 与 Transpose 对比、Shape 修改校验、英文界面）</b></summary>

| `ConvTranspose` 转置卷积散步累加动画 | `MatMul` 逐元素行×列点积计算 |
| :---: | :---: |
| ![ConvTranspose 动态演示](./assets/demo_conv_transpose.gif) | ![MatMul 矩阵乘法](./assets/op_matmul.png) |

| `Reshape`（行主序展平重塑） | `Transpose`（轴置换与 Reshape 对比） |
| :---: | :---: |
| ![Reshape 演示](./assets/op_reshape.png) | ![Transpose 演示](./assets/op_transpose.png) |

| 手动修改 Shape 与实时合法性校验 | 英文界面无缝切换总览 |
| :---: | :---: |
| ![修改 Shape 实时校验](./assets/interactive_shape_edit.png) | ![英文界面总览](./assets/overview_model_explorer.png) |

</details>

---

## 核心功能（Features）

- **交互式 ONNX 算子动态教学（165 / 227 个标准算子）**：
  - 覆盖全部 **13 个深度学习核心分类的 100%**（包括 `Conv`、`ConvTranspose`、`DepthToSpace`、`Reshape`、`Transpose`、`GridSample`、`Resize`、`LayerNormalization`、`BatchNormalization`、`Softmax`、`Attention`、`RotaryEmbedding`、`LSTM`、`GRU`、`QuantizeLinear` 等）。
  - 支持在线修改 **输入 Shape**、**Tensor 数值**、**Opset 版本** 与 **算子参数**，实时触发合法性校验与报错定位提示。
  - **逐元素动态演示与双向溯源**：动画分步高亮读取与写入位置；点击任意输出元素可反查来源坐标及公式，点击输入元素可高亮参与计算的全部输出位置。
  - **统一动画播放控制**：默认开启循环播放（最后一步停留 1 秒展示完整结果）、支持 **8 档同步变速**（`0.1×`、`0.25×`、`0.5×`、`0.75×`、`1×`、`1.5×`、`2×`、`4×`，自动保存至 `localStorage`）、单步前进/回退、进度条拖拽及全套快捷键。
- **集成官方 Netron 的离线模型计算图分析**：
  - 本地离线集成 **Netron `v9.4.0`**（MIT 协议，移除遥测，零外网访问），提供从上到下的紧凑 DAG 布局、Web Worker 异步 Dagre 计算、卷积/偏置维度内联（如 `W 〈32×3×3×3〉`、`B 〈32〉`）、连接线 Tensor Shape 标注与小地图导航。
  - 支持 **完整模型（Full Graph）**（默认以 `1×` 可读比例定位至顶层模型输入）与 **局部邻域（Neighborhood）**（以选中节点为中心的 `1/2/3/5/10/20/自定义` 跳）随时无损切换。
  - 支持按节点名称、算子类型、中英文语义别名、Tensor 名称、dtype 与多种 Shape 写法（`1×4×272×352`、`1x4x272x352`、`[1,4,272,352]`）模糊搜索定位。
- **计算图与算子实验室双向联动**：
  - 基于 SSA 输出 Tensor 映射表（`output_to_node_id`）实现稳定双射，无名称节点或重名节点同样准确匹配。
  - 选中模型节点后，右侧面板提供三大标签页：
    1. **真实节点**：展示真实输入/输出 Shape、dtype、属性、参数量、权重与激活内存占用、理论 MACs/FLOPs 与上下游列表。
    2. **缩小教学**：根据真实节点属性生成缩小维度教学用例，保留原始计算语义直接播放动画。
    3. **原理及代码**：中英文原理解释、KaTeX 数学公式、Shape 推导、NumPy / PyTorch / C++ 参考代码与 ONNX 官方文档链接。
- **本地便捷导入与 CLI 快速启动**：
  - 支持从本地文件管理器将 `.onnx` 及配套 External Data 外部权重文件**直接拖入窗口**打开，支持大文件加载进度条与取消加载。
  - 提供 `onnx-lab [model.onnx]` 命令行入口，自动复用已运行的服务并在浏览器打开对应模型。
- **中英文界面无损切换**：
  - 顶栏一键切换 **简体中文 / English**，不重新加载模型，不丢失当前选中节点、输入参数及动画播放进度。

---

## 支持的 ONNX 算子覆盖情况

基于当前内置 `onnx` Schema 共收录 **227 个标准 ONNX 算子**：
- **165 个算子（72.7%）** 已支持完整交互式动态演示与 ONNX Runtime 数值一致性校验，覆盖全部 **13 个核心深度学习分类**；
- 其余 **62 个算子** 当前处于仅说明状态（控制流 `If`/`Loop`/`Scan` 3 个、传统机器学习 19 个、其他稀疏/序列/音频长尾算子 40 个）。

<details>
<summary><b>点击展开 13 类交互式算子详细覆盖清单（165 / 227）</b></summary>

| 算子类别 | 可演示 / 总数 | 代表性可演示算子 |
| :--- | :---: | :--- |
| 基础数学 | `38 / 38` | `Abs`, `Acos`, `Add`, `Clip`, `Div`, `Exp`, `Mul`, `Pow`, `Sin`, `Sqrt`, `Sub`, `Sum`, `Where` |
| 激活函数 | `23 / 23` | `Celu`, `Elu`, `Gelu`, `HardSigmoid`, `HardSwish`, `LeakyRelu`, `LogSoftmax`, `PRelu`, `Relu`, `Sigmoid`, `Softmax`, `Swish` |
| 比较与逻辑 | `17 / 17` | `And`, `BitShift`, `BitwiseAnd`, `BitwiseNot`, `Equal`, `Greater`, `GreaterOrEqual`, `IsNaN`, `Less`, `Not`, `Or`, `Xor` |
| 形状与重排 | `15 / 15` | `Concat`, `DepthToSpace`, `Expand`, `Flatten`, `Pad`, `Reshape`, `Slice`, `SpaceToDepth`, `Split`, `Squeeze`, `Tile`, `Transpose` |
| 索引与写入 | `13 / 13` | `ArgMax`, `ArgMin`, `Compress`, `Gather`, `GatherElements`, `GatherND`, `NonZero`, `OneHot`, `ScatterElements`, `ScatterND`, `TopK` |
| 归约运算 | `13 / 13` | `CumProd`, `CumSum`, `ReduceL1`, `ReduceL2`, `ReduceLogSum`, `ReduceLogSumExp`, `ReduceMax`, `ReduceMean`, `ReduceMin`, `ReduceProd`, `ReduceSum` |
| 卷积与池化 | `9 / 9` | `AveragePool`, `Conv`, `ConvInteger`, `ConvTranspose`, `GlobalAveragePool`, `GlobalLpPool`, `GlobalMaxPool`, `LpPool`, `MaxPool` |
| 矩阵与循环 | `9 / 9` | `Det`, `Einsum`, `GRU`, `Gemm`, `LSTM`, `MatMul`, `MatMulInteger`, `QLinearMatMul`, `RNN` |
| 归一化 | `8 / 8` | `BatchNormalization`, `GroupNormalization`, `InstanceNormalization`, `LRN`, `LayerNormalization`, `LpNormalization`, `MeanVarianceNormalization`, `RMSNormalization` |
| 类型转换与量化 | `7 / 7` | `Cast`, `CastLike`, `DequantizeLinear`, `DynamicQuantizeLinear`, `QLinearConv`, `QLinearMatMul`, `QuantizeLinear` |
| 形状计算 | `6 / 6` | `Constant`, `ConstantOfShape`, `EyeLike`, `Range`, `Shape`, `Size` |
| 图像与采样 | `5 / 5` | `AffineGrid`, `GridSample`, `Resize`, `RoiAlign`, `Upsample` |
| Transformer 相关 | `2 / 2` | `Attention`, `RotaryEmbedding` |

</details>

---

## 支持平台

| 操作系统 | 支持状态 | 说明 |
| :--- | :---: | :--- |
| **Linux (Ubuntu 20.04 / 22.04+)** | **已完整支持** | 已完成 `install.sh`、`start.sh`、`onnx-lab` 命令行及 `.desktop` 桌面菜单验证 |
| **Windows 10 / 11** | 计划支持（`v0.2.0`） | 尚未适配，将在后续版本补充 PowerShell 安装/启动脚本与路径兼容验证 |
| **macOS** | 暂未测试 | 理论上可手动运行前后端，暂未提供打包测试 |

---

## 使用 Docker 运行

使用 Docker 和 Docker Compose，无需在主机上安装 Python 或 Node.js。在仓库根目录执行：

```bash
docker compose up --build
# 浏览器访问 http://127.0.0.1:8765
```

按 `Ctrl+C` 停止前台服务，也可以执行 `docker compose down`。Compose 配置仅将服务端口绑定到本机。

也可以直接构建并运行镜像：

```bash
docker build -t onnx-visual-lab .
docker run --rm -p 127.0.0.1:8765:8765 onnx-visual-lab
```

---

## 快速安装（Linux）

### 环境要求
- **Python**: `3.10+`（需具备 `python3-venv` 或 `virtualenv`）
- **Node.js & npm**: `Node.js 18+`（用于编译离线前端资源）

### 一键安装

```bash
git clone https://github.com/Xinyu-Lv/ONNX-Visual-Lab.git
cd ONNX-Visual-Lab
bash install.sh
```

`install.sh` 会自动创建独立 `.venv`、安装 `requirements.txt` 中的运行时后端依赖、构建 `frontend/dist/` 离线静态资源、生成 `sample_models/` 中的内置示例模型，并将 `onnx-lab` 命令与桌面菜单项安装到当前用户的 `~/.local/` 下。

可选安装参数：
- `bash install.sh --dev` — 额外安装开发与测试依赖（`requirements-dev.txt`，包含 `pytest`、`httpx`、`onnxruntime`）。
- `bash install.sh --no-desktop` — 仅完成本地环境搭建，跳过安装 `~/.local/bin` 命令与桌面菜单项。

### 卸载与清理（Linux）

```bash
bash scripts/linux/uninstall_desktop.sh
rm -rf ~/.cache/onnx-visual-lab   # 可选：清理运行日志、PID 文件及独立窗口配置缓存
```

---

## 常见问题排查（FAQ）

- **Ubuntu/Debian 提示缺少 `python3-venv`**：执行 `sudo apt update && sudo apt install -y python3-venv` 后重新运行 `bash install.sh`。
- **提示 `8765` 端口已被占用**：可临时指定其他端口启动：`PORT=8766 bash start.sh` 或 `onnx-lab --port 8766`。
- **执行 `onnx-lab` 提示找不到命令**：请检查 `~/.local/bin` 是否在环境变量 `PATH` 中（可在 `~/.bashrc` 追加 `export PATH="$HOME/.local/bin:$PATH"`），或直接使用 `bash start.sh` 启动。
- **前端构建报错**：请确认系统 `node -v` 为 `18+`（推荐 LTS `20+`）。

---

## 快速启动与使用

### 方式一：通过 `onnx-lab` 命令行启动（推荐）

```bash
onnx-lab                        # 启动软件并打开界面
onnx-lab model.onnx             # 使用相对路径直接打开模型
onnx-lab /path/to/model.onnx    # 使用绝对路径打开模型（若后台已启动则直接复用）
onnx-lab --lang en model.onnx   # 指定英文界面启动（默认简体中文）
onnx-lab --web                  # 在默认浏览器标签页打开
onnx-lab status | stop | restart
```

> **Ubuntu 桌面右键打开**：安装后可在文件管理器中右键任意 `.onnx` 文件，选择 **使用其他程序打开 → ONNX Visual Lab**（不会篡改系统原有的默认打开方式）。

### 方式二：前台脚本启动

```bash
bash start.sh
# 浏览器访问: http://127.0.0.1:8765
```

---

## 键盘快捷键

当光标位于参数或数值输入框内时，会自动禁用相关动画快捷键以免干扰输入：

| 按键 | 功能 |
| :--- | :--- |
| `Space` | 播放 / 暂停算子动画 |
| `←` / `→` | 上一步 / 下一步 |
| `↑` / `↓` | 提高 / 降低一档播放速度（`0.1×`–`4×`） |
| `R` | 从第 1 步重新播放 |
| `L` | 开启 / 关闭循环播放 |
| `Ctrl+K` | 全局搜索算子或中英文别名 |
| `Ctrl+O` | 选择并打开本地 `.onnx` 模型 |

---

## 技术架构与目录说明

```mermaid
flowchart TD
    UI["React + TypeScript 前端界面（算子实验室 & 模型分析）"] --> Adapter["NetronAdapter（统一计算图适配层）"]
    Adapter <-->|"同源 postMessage 双向事件"| Host["零遥测离线 Netron 宿主（third_party/netron/oxlab）"]
    Host --> Netron["Netron v9.4.0 内核（view.js / onnx.js / dagre Web Worker）"]
    UI <-->|"REST API + 轻量拓扑导出"| API["FastAPI 本地后端（127.0.0.1:8765）"]
    API --> Inspector["模型解析与推导（ONNX Parser / Shape Inference / SSA 映射）"]
    API --> Ops["165 个可演示算子 & 通用动画模板 + ORT 数值验真"]
```

```text
ONNX_Visual_Lab/
├── assets/                       # README 截图、GIF 演示与视觉素材
├── backend/
│   ├── app/
│   │   ├── api/                  # catalog / lab / model 路由
│   │   ├── core/                 # Schema 加载、注册表、国际化、张量工具
│   │   ├── model_inspector/      # .onnx 解析、Shape 推导、Netron 轻量拓扑导出
│   │   └── operators/            # 复杂算子专有动画与可复用通用模板
│   └── tests/                    # 自动化单元测试与 ORT 数值一致性验证
├── docs/
│   └── ADDING_OPERATORS.md       # 新增可演示算子开发指南
├── frontend/                     # React 19 + TypeScript + Vite + KaTeX
│   └── src/adapters/netron/      # 隔离 Netron DOM 的统一适配层
├── packaging/                    # 本地启动控制器与 SVG 矢量图标
├── sample_models/                # 公开轻量教学示例模型（共 ~20 KB）
├── scripts/
│   ├── generate_sample_models.py # 重新生成示例模型脚本
│   └── linux/                    # Linux 桌面入口安装 / 卸载脚本
├── third_party/netron/           # 内嵌 Netron v9.4.0 (MIT) 与离线宿主
├── install.sh                    # Linux 一键安装脚本
├── requirements.txt              # 核心运行时 Python 依赖
├── requirements-dev.txt          # 开发与自动化测试依赖
├── start.sh                      # 前台启动脚本
├── LICENSE                       # MIT 开源协议
└── THIRD_PARTY_NOTICES.md        # 第三方开源组件版权与协议声明
```

---

## 开发与测试

```bash
# 运行后端单元测试与 ONNX Runtime 数值一致性测试
.venv/bin/pytest -q

# 可选：通过环境变量指定本地真实模型运行扩展集成测试
ONNX_LAB_TEST_YOLO26S=/path/to/model.onnx .venv/bin/pytest -q

# 前端 TypeScript 类型检查与构建
cd frontend && npx tsc --noEmit && npm run build
```

如需为项目贡献新的可演示算子，请参考 [docs/ADDING_OPERATORS.md](./docs/ADDING_OPERATORS.md)。

---

## 发展路线图（Roadmap）

以下功能尚处于规划或待开发阶段，将按版本迭代逐步推进：

- **Windows 10/11 原生适配** *（目标版本：`v0.2.0`）*：补齐 PowerShell 安装与启动脚本、Windows 路径/进程管理兼容及实机测试。
- **Memory Layout Lab（内存布局实验室）**：支持 `NCHW`、`NHWC`、`NC1HWC2` 及端侧 NPU 通道对齐存储排布可视化对比。
- **Optimization Lab（图优化与算子融合实验室）**：支持常见算子等价替换与端侧部署性能权衡对比分析。
- **控制流子图下钻**：支持点击 `If` / `Loop` / `Scan` 展开查看内部子图计算流。
- **万级节点大模型优化**：针对完整 LLM / 多模态解码器提供分层块折叠与 Canvas/LOD 渲染加速。

---

## 参与贡献

欢迎提交 Issue、改进建议以及新的算子动画实现！

1. Fork 本仓库并从 `main` 创建功能分支（例如 `git switch -c feat/my-operator`）。
2. 提交前请确保未包含任何个人本机路径、私有模型权重或 `.env` 文件。
3. 提交 Pull Request 前请确认 `.venv/bin/pytest -q` 与 `cd frontend && npx tsc --noEmit && npm run build` 全部通过。

---

## 开源协议与致谢

- **开源协议**：本项目采用 [MIT License](./LICENSE) 开源（`Copyright (c) 2026 Xinyu Lv`）。
- **致谢 Netron**：本项目的模型计算图分析模块本地集成了 **[Netron](https://github.com/lutzroeder/netron)**（`v9.4.0`，MIT License，Copyright (c) Lutz Roeder）提供离线 ONNX 图布局与渲染能力。完整的第三方许可证与版权声明详见 [third_party/netron/LICENSE](./third_party/netron/LICENSE) 与 [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md)。
