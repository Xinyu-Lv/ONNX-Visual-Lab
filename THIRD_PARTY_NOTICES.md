# Third-Party Notices and Licenses

ONNX Visual Lab is licensed under the [MIT License](LICENSE) (`Copyright (c) 2026 Xinyu Lv`).

To keep authorship and open-source compliance unambiguous:
- **First-party / original components**: `backend/`, `frontend/src/` (including `frontend/src/adapters/netron/`), `packaging/`, `scripts/`, `sample_models/`, and `third_party/netron/oxlab/`.
- **Vendored third-party components**: `third_party/netron/source/` (unmodified upstream files; original copyright notices and license texts are preserved intact).

---

## 1. Vendored Third-Party Software (Distributed with Source)

### Netron
- **Copyright**: Copyright (c) Lutz Roeder
- **License**: MIT License ([third_party/netron/LICENSE](third_party/netron/LICENSE))
- **Upstream Repository**: https://github.com/lutzroeder/netron
- **Version / Commit**: `v9.4.0` (`66395848d534d2488f1e1bc7ae27d46b37e38063`)
- **Provenance & Modifications**: `third_party/netron/source/` contains unmodified files from Netron `v9.4.0/source` (documented in [third_party/netron/VERSION.md](third_party/netron/VERSION.md) and [third_party/patches/README.md](third_party/patches/README.md)). Upstream `browser.js` and `index.html` were omitted and replaced by our offline, zero-telemetry host under `third_party/netron/oxlab/`.
- **Usage**: Local offline ONNX model graph parsing, Dagre Web Worker layout, SVG rendering, and ONNX schema/node styling.

```text
MIT License

Copyright (c) Lutz Roeder

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 2. Backend Python Dependencies (`requirements.txt`)

Installed locally via `pip` into `.venv` (not redistributed in source form inside this repository):

| Package | Version | License |
| :--- | :--- | :--- |
| FastAPI | `0.162.5` | MIT |
| Starlette | `1.7.0` | BSD-3-Clause |
| Uvicorn | `0.54.0` | BSD-3-Clause |
| Pydantic | `2.14.4` | MIT |
| ONNX | `1.23.2` | Apache-2.0 |
| ONNX Runtime | `1.23.2` | MIT |
| NumPy | `2.2.6` | BSD-3-Clause |
| python-multipart | `0.0.32` | Apache-2.0 |
| Protobuf | `7.37.0` | BSD-3-Clause |
| PyYAML | `6.0.5` | MIT |
| SymPy | `1.14.0` | BSD-3-Clause |
| HTTPX | `0.29.0` | BSD-3-Clause |
| Pytest | `9.2.0` | MIT |
| certifi *(transitive)* | `2026.11.20` | MPL-2.0 |

---

## 3. Frontend JavaScript / TypeScript Dependencies (`frontend/package.json`)

Installed via `npm` and bundled locally during `npm run build`:

| Package | Version | License |
| :--- | :--- | :--- |
| React / React DOM | `19.3.1` | MIT |
| KaTeX | `0.16.47` | MIT |
| Lucide React | `0.475.0` | ISC |
| Vite | `6.4.6` | MIT |
| TypeScript *(dev)* | `5.9.3` | Apache-2.0 |
| `@vitejs/plugin-react` *(dev)* | `4.7.0` | MIT |
