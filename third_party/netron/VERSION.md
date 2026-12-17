# Netron Vendoring Record

- **Project**: Netron
- **Author**: Lutz Roeder
- **Upstream Repository**: https://github.com/lutzroeder/netron
- **Version / Tag**: `v9.4.0`
- **Commit SHA**: `66395848d534d2488f1e1bc7ae27d46b37e38063`
- **Commit Date**: `2026-12-11T21:53:25Z`
- **License**: MIT License (see `third_party/netron/LICENSE`)

## Vendored Files (`third_party/netron/source/`)

Unmodified upstream files from Netron `v9.4.0/source`:
- Core viewer & graph layout: `view.js`, `grapher.js`, `grapher.css`, `dagre.js`, `worker.js`, `base.js`
- Format & archive helpers required by `view.js` / `onnx.js`: `protobuf.js`, `json.js`, `xml.js`, `text.js`, `zip.js`, `tar.js`, `hdf5.js`, `flatbuffers.js`, `flexbuffers.js`, `python.js`
- ONNX parser & schema metadata: `onnx.js`, `onnx-proto.js`, `onnx-schema.js`, `onnx-metadata.json`

`browser.js` and `index.html` were intentionally omitted and replaced with a dedicated offline, zero-telemetry host in `third_party/netron/oxlab/` (`viewer.html`, `oxlab-host.js`, `oxlab-theme.css`).

## Upgrade Procedure

To upgrade Netron to a newer tag (e.g. `vX.Y.Z`):
1. Replace the files in `third_party/netron/source/` and `third_party/netron/LICENSE` from upstream `source/` at that tag.
2. Verify that `third_party/netron/oxlab/oxlab-host.js` still matches `view.View`, `view.Host`, and `view.Graph` method signatures (`showNodeProperties`, `showConnectionProperties`, `showTensorProperties`, `render`, `_updateZoom`, `_table`, `scrollTo`).
3. Update this `VERSION.md` and run the backend + browser integration tests.
