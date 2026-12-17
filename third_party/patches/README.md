# Netron Integration Patches

**No upstream source files in `third_party/netron/source/` were modified.**

All ONNX Visual Lab customization (native sidebar/toolbar suppression, offline local host implementation, telemetry removal, bidirectional `postMessage` bridge, dark theme overrides, search-hit highlights, edge-label toggle, and interactive minimap) is isolated cleanly inside:
- `third_party/netron/oxlab/viewer.html`
- `third_party/netron/oxlab/oxlab-host.js`
- `third_party/netron/oxlab/oxlab-theme.css`

This keeps `third_party/netron/source/` 100% identical to upstream Netron `v9.4.0` for easy verification and future upgrades.
