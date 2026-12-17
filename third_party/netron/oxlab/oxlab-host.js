import { View } from '../source/view.js';
import { BinaryStream } from '../source/base.js';

/**
 * Dedicated zero-telemetry offline host for Netron v9.4.0 inside ONNX Visual Lab.
 * Bridges Netron Viewer <-> NetronAdapter via window.postMessage without mutating
 * any file in third_party/netron/source/.
 */
class OxlabFetchContext {
  constructor(identifier, bytes, host) {
    this._identifier = identifier;
    this._stream = new BinaryStream(bytes);
    this._host = host;
  }

  get identifier() {
    return this._identifier;
  }

  get stream() {
    return this._stream;
  }

  async asset(file) {
    return this._host.asset(file);
  }

  async fetch(file) {
    const stream = await this._host.fetch(file, null);
    return new OxlabFetchContext(file, stream instanceof BinaryStream ? stream.peek(stream.length) : new Uint8Array(0), this._host);
  }

  async require(id) {
    return this._host.require(id);
  }

  error(error, fatal) {
    this._host.exception(error, fatal);
  }
}

const VENDORED_MODULES = new Set([
  'onnx', 'onnx-proto', 'onnx-schema',
  'view', 'grapher', 'dagre', 'base',
  'protobuf', 'json', 'xml', 'text',
  'zip', 'tar', 'hdf5', 'flatbuffers', 'flexbuffers', 'python',
]);
const VENDORED_ASSETS = new Set(['onnx-metadata.json']);

class OxlabHost {
  constructor() {
    this._window = window;
    this._document = window.document;
    this._storage = new Map();
    this._assets = new Map();
    this._view = null;
    this._environment = {
      name: 'ONNX Visual Lab',
      type: 'Browser',
      version: '0.1.0',
      packaged: false,
      platform: /(Mac|iPhone|iPod|iPad)/i.test(navigator.platform || '') ? 'darwin' : 'linux',
      agent: navigator.userAgent.toLowerCase().includes('safari') && !navigator.userAgent.toLowerCase().includes('chrome') ? 'safari' : '',
      menu: false,
      serial: false,
    };
  }

  get window() {
    return this._window;
  }

  get document() {
    return this._document;
  }

  get version() {
    return this._environment.version;
  }

  get type() {
    return this._environment.type;
  }

  environment(name) {
    return this._environment[name];
  }

  get(name) {
    return this._storage.has(name) ? this._storage.get(name) : undefined;
  }

  set(name, value) {
    this._storage.set(name, value);
  }

  delete(name) {
    this._storage.delete(name);
  }

  update(_data) {
    // Handled by ONNX Visual Lab host UI.
  }

  async view(viewInstance) {
    this._view = viewInstance;
  }

  async start() {
    // Netron Viewer is controlled externally via postMessage commands.
  }

  async require(id) {
    const clean = id.replace(/^\.\//, '');
    if (!VENDORED_MODULES.has(clean)) {
      return {};
    }
    return import(`../source/${clean}.js`);
  }

  worker(id) {
    const clean = id.replace(/^\.\//, '');
    return new this._window.Worker(`../source/${clean}.js`, { type: 'module' });
  }

  async save(_name, extension, defaultPath) {
    return `${defaultPath}.${extension}`;
  }

  async export(_file, _blob) {
    // Handled by outer app if needed.
  }

  async execute(_name) {
    // Toolbar / file opening owned by ONNX Visual Lab.
  }

  async asset(file) {
    if (!VENDORED_ASSETS.has(file)) {
      return '{}';
    }
    if (!this._assets.has(file)) {
      const url = `../source/${file}`;
      const promise = fetch(url).then((resp) => {
        if (!resp.ok) throw new Error(`Failed to load local asset ${url}: HTTP ${resp.status}`);
        return resp.text();
      });
      promise.catch(() => this._assets.delete(file));
      this._assets.set(file, promise);
    }
    return this._assets.get(file);
  }

  async fetch(file, encoding, base) {
    const url = base ? `${base}/${file}` : `../source/${file}`;
    const resp = await fetch(url);
    if (!resp.ok) {
      throw new Error(`Failed to load ${url}: HTTP ${resp.status}`);
    }
    if (encoding === 'utf-8') {
      return resp.text();
    }
    const buf = await resp.arrayBuffer();
    return new BinaryStream(new Uint8Array(buf));
  }

  openURL(_url) {
    // External links blocked inside graph viewer.
  }

  async message(_text, _action) {
    return 0;
  }

  event(_name, _params) {
    // Zero telemetry offline mode.
  }

  exception(error, fatal) {
    const msg = error instanceof Error ? error.message : String(error || 'Unknown Netron error');
    console.error('[oxlab-netron]', error);
    if (window.parent && window.parent !== window) {
      window.parent.postMessage({ type: 'netron:error', message: msg, fatal: Boolean(fatal) }, '*');
    }
  }
}

function postToParent(payload) {
  if (window.parent && window.parent !== window) {
    window.parent.postMessage(payload, '*');
  }
}

function collectNodeIO(nodeVal) {
  const inputs = [];
  const outputs = [];
  for (const arg of nodeVal?.inputs || []) {
    for (const v of arg?.value || []) {
      if (v && v.name && !v.initializer) inputs.push(v.name);
    }
  }
  for (const arg of nodeVal?.outputs || []) {
    for (const v of arg?.value || []) {
      if (v && v.name) outputs.push(v.name);
    }
  }
  return { inputs, outputs };
}

class OxlabNetronController {
  constructor() {
    this.host = new OxlabHost();
    this.view = new View(this.host);
    this.ready = false;
    this.loadSeq = 0;
    this.abortCtrl = null;
    this.currentModelId = null;
    this.currentUrl = null;
    this.currentFilename = 'model.onnx';
    this.currentNodeIndexMap = null;
    this.currentShowShapes = true;
    this.currentShowMinimap = true;
    this.nodeIdToKey = new Map();
    this.nodeIdToElement = new Map();
    this.keyToNodeId = new Map();
    this.minimapNodes = [];
    this.minimapBounds = { x: 0, y: 0, width: 1, height: 1 };
    this._minimapBound = false;
  }

  async init() {
    if (this.view._modelFactoryService && Array.isArray(this.view._modelFactoryService._factories)) {
      this.view._modelFactoryService._factories = this.view._modelFactoryService._factories.filter(
        (entry) => entry.module === './onnx'
      );
    }
    this._installKeyboardForwarder();
    this._patchViewHooks();
    await this.view.start();
    // Apply ONNX Visual Lab defaults: weights folded cleanly inside nodes, attributes compact
    this.view._options.weights = true;
    this.view._options.attributes = false;
    this.view._options.names = false;
    this.view._options.direction = 'vertical';
    this.view._options.mousewheel = 'scroll';
    this._bindMinimap();
    this._bindScrollSync();
    this.ready = true;
    postToParent({ type: 'netron:ready' });
  }

  _installKeyboardForwarder() {
    document.addEventListener(
      'keydown',
      (e) => {
        const keyLower = (e.key || '').toLowerCase();
        const isCtrlShortcut = (e.ctrlKey || e.metaKey) && (keyLower === 'k' || keyLower === 'o');
        const isPlaybackShortcut =
          !e.ctrlKey &&
          !e.metaKey &&
          !e.altKey &&
          (e.code === 'Space' ||
            e.key === 'ArrowLeft' ||
            e.key === 'ArrowRight' ||
            e.key === 'ArrowUp' ||
            e.key === 'ArrowDown' ||
            keyLower === 'r' ||
            keyLower === 'l');
        if (isCtrlShortcut || isPlaybackShortcut) {
          e.preventDefault();
          e.stopPropagation();
          postToParent({
            type: 'netron:shortcut',
            key: e.key,
            code: e.code,
            ctrlKey: e.ctrlKey,
            metaKey: e.metaKey,
            shiftKey: e.shiftKey,
            altKey: e.altKey,
          });
        }
      },
      true
    );
  }

  _patchViewHooks() {
    const self = this;
    const origShow = this.view.show.bind(this.view);
    this.view.show = (page) => {
      origShow(page);
      document.body.classList.remove('welcome', 'spinner', 'message', 'notification', 'alert');
      document.body.classList.add('default');
    };

    this.view.showModelProperties = () => {
      postToParent({ type: 'netron:model-properties-requested' });
    };

    this.view.showTargetProperties = () => {
      postToParent({ type: 'netron:model-properties-requested' });
    };

    this.view.showNodeProperties = (node, source) => {
      if (!node) return;
      if (self.view._target && source !== 'oxlab-sync') {
        self.view._target.select([node], 'oxlab-click');
      }
      const nodeId = self._resolveBackendNodeId(node);
      const io = collectNodeIO(node);
      postToParent({
        type: 'netron:node-selected',
        nodeId,
        opType: node?.type?.name || '',
        name: node?.name || '',
        inputs: io.inputs,
        outputs: io.outputs,
      });
      self._scheduleMinimapRedraw();
    };

    this.view.showConnectionProperties = (value, from, to) => {
      if (!value) return;
      const fromNodeId = from ? self._resolveBackendNodeId(from) : null;
      const toNodeIds = Array.isArray(to) ? to.map((n) => self._resolveBackendNodeId(n)).filter(Boolean) : [];
      postToParent({
        type: 'netron:tensor-selected',
        tensorName: value.name || '',
        fromNodeId,
        toNodeIds,
        shape: value?.type?.shape?.dimensions || null,
        dtype: value?.type?.dataType || '',
      });
    };

    this.view.showTensorProperties = (arg) => {
      const vals = Array.isArray(arg?.value) ? arg.value : [];
      const first = vals[0];
      if (!first) return;
      postToParent({
        type: 'netron:tensor-selected',
        tensorName: first.name || '',
        fromNodeId: null,
        toNodeIds: [],
        shape: first?.type?.shape?.dimensions || null,
        dtype: first?.type?.dataType || '',
      });
    };
  }

  _resolveBackendNodeId(nodeVal) {
    if (!nodeVal) return null;
    if (this.keyToNodeId.has(nodeVal)) {
      return this.keyToNodeId.get(nodeVal);
    }
    const { outputs } = collectNodeIO(nodeVal);
    const outMap = this.currentNodeIndexMap?.output_to_node_id || {};
    for (const outName of outputs) {
      if (outMap[outName]) {
        return outMap[outName];
      }
    }
    return null;
  }

  _rebuildNodeMapping() {
    this.nodeIdToKey.clear();
    this.nodeIdToElement.clear();
    this.keyToNodeId.clear();

    const target = this.view._target;
    if (!target || !target._table) return;

    const outMap = this.currentNodeIndexMap?.output_to_node_id || {};
    const sigList = this.currentNodeIndexMap?.nodes || [];
    const byNameOp = new Map();
    for (const item of sigList) {
      if (item.name) {
        byNameOp.set(`${item.op_type}::${item.name}`, item.node_id);
      }
    }

    for (const [key, entry] of target._table.entries()) {
      if (!entry || !entry.element || !key || !key.type || !Array.isArray(key.outputs)) {
        continue;
      }
      const { inputs, outputs } = collectNodeIO(key);
      let matchedId = null;
      for (const outName of outputs) {
        if (outMap[outName] && !this.nodeIdToKey.has(outMap[outName])) {
          matchedId = outMap[outName];
          break;
        }
      }
      if (!matchedId && key.name) {
        const cand = byNameOp.get(`${key.type.name}::${key.name}`);
        if (cand && !this.nodeIdToKey.has(cand)) {
          matchedId = cand;
        }
      }
      if (!matchedId) {
        for (const item of sigList) {
          if (this.nodeIdToKey.has(item.node_id)) continue;
          if (item.op_type === key.type.name && outputs.some((o) => item.outputs.includes(o))) {
            matchedId = item.node_id;
            break;
          }
          if (item.op_type === key.type.name && inputs.length > 0 && inputs.every((inp) => item.inputs.includes(inp))) {
            matchedId = item.node_id;
            break;
          }
        }
      }
      if (matchedId) {
        this.nodeIdToKey.set(matchedId, key);
        this.nodeIdToElement.set(matchedId, entry.element);
        this.keyToNodeId.set(key, matchedId);
      }
    }
  }

  _collectMinimapGeometry() {
    this.minimapNodes = [];
    const canvas = document.getElementById('canvas');
    const target = this.view._target;
    if (!canvas || !target) return;
    const width = Math.max(1, target._width || 1);
    const height = Math.max(1, target._height || 1);
    this.minimapBounds = { x: 0, y: 0, width, height };

    const origin = document.getElementById('origin');
    let tx = 0;
    let ty = 0;
    if (origin) {
      const tf = origin.getAttribute('transform') || '';
      const m = tf.match(/translate\(\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\)/);
      if (m) {
        tx = parseFloat(m[1]) || 0;
        ty = parseFloat(m[2]) || 0;
      }
    }

    for (const [key, entry] of (target._table ? target._table.entries() : [])) {
      if (!entry || !entry.element || !key || !key.type) continue;
      if (typeof entry.x === 'number' && typeof entry.y === 'number' && typeof entry.width === 'number' && typeof entry.height === 'number') {
        this.minimapNodes.push({
          key,
          x: entry.x + tx,
          y: entry.y + ty,
          w: entry.width,
          h: entry.height,
        });
      }
    }
    if (this.minimapNodes.length === 0) {
      const nodeEls = canvas.querySelectorAll('g.graph-node, g.node');
      for (const el of nodeEls) {
        const tf = el.getAttribute('transform') || '';
        const m = tf.match(/translate\(\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\)/);
        if (m) {
          this.minimapNodes.push({
            key: null,
            x: (parseFloat(m[1]) || 0) + tx,
            y: (parseFloat(m[2]) || 0) + ty,
            w: 110,
            h: 44,
          });
        }
      }
    }
    this._drawMinimap();
  }

  _drawMinimap() {
    const canvasEl = document.getElementById('oxlab-minimap');
    const container = document.getElementById('target');
    const target = this.view._target;
    if (!canvasEl || !container || !target) return;

    const ctx = canvasEl.getContext('2d');
    const mw = canvasEl.width;
    const mh = canvasEl.height;
    ctx.clearRect(0, 0, mw, mh);

    const totalW = Math.max(1, target._width || 1);
    const totalH = Math.max(1, target._height || 1);
    const scale = Math.min((mw - 8) / totalW, (mh - 8) / totalH);
    const ox = (mw - totalW * scale) / 2;
    const oy = (mh - totalH * scale) / 2;

    const cs = getComputedStyle(document.documentElement);
    const nodeColor = cs.getPropertyValue('--ox-minimap-node').trim() || '#94a3b8';
    const selColor = cs.getPropertyValue('--ox-minimap-sel').trim() || '#2563eb';
    const vpFill = cs.getPropertyValue('--ox-minimap-vp').trim() || 'rgba(37, 99, 235, 0.18)';
    const vpStroke = cs.getPropertyValue('--ox-minimap-vp-bd').trim() || '#2563eb';

    const selectedKeys = new Set();
    if (target._selection) {
      for (const el of target._selection) {
        if (el?.value) selectedKeys.add(el.value);
      }
    }

    for (const n of this.minimapNodes) {
      const rx = ox + n.x * scale;
      const ry = oy + n.y * scale;
      const rw = Math.max(2, n.w * scale);
      const rh = Math.max(1.5, n.h * scale);
      ctx.fillStyle = n.key && selectedKeys.has(n.key) ? selColor : nodeColor;
      ctx.fillRect(rx, ry, rw, rh);
    }

    const zoom = target._zoom || 1;
    const vx = ox + (container.scrollLeft / zoom) * scale;
    const vy = oy + (container.scrollTop / zoom) * scale;
    const vw = (container.clientWidth / zoom) * scale;
    const vh = (container.clientHeight / zoom) * scale;
    ctx.fillStyle = vpFill;
    ctx.strokeStyle = vpStroke;
    ctx.lineWidth = 1.2;
    ctx.fillRect(vx, vy, vw, vh);
    ctx.strokeRect(vx, vy, vw, vh);
  }

  _scheduleMinimapRedraw() {
    if (this._mmRaf) return;
    this._mmRaf = window.requestAnimationFrame(() => {
      this._mmRaf = null;
      this._drawMinimap();
    });
  }

  _bindScrollSync() {
    if (this._scrollBound) return;
    this._scrollBound = true;
    const container = document.getElementById('target');
    if (container) {
      container.addEventListener('scroll', () => this._scheduleMinimapRedraw(), { passive: true });
      window.addEventListener('resize', () => this._scheduleMinimapRedraw());
    }
  }

  _bindMinimap() {
    if (this._minimapBound) return;
    this._minimapBound = true;
    const mm = document.getElementById('oxlab-minimap');
    if (!mm) return;

    const jumpToClient = (clientX, clientY) => {
      const container = document.getElementById('target');
      const target = this.view._target;
      if (!container || !target) return;
      const rect = mm.getBoundingClientRect();
      const px = clientX - rect.left;
      const py = clientY - rect.top;
      const totalW = Math.max(1, target._width || 1);
      const totalH = Math.max(1, target._height || 1);
      const scale = Math.min((mm.width - 8) / totalW, (mm.height - 8) / totalH);
      const ox = (mm.width - totalW * scale) / 2;
      const oy = (mm.height - totalH * scale) / 2;
      const zoom = target._zoom || 1;
      const graphX = (px - ox) / scale;
      const graphY = (py - oy) / scale;
      container.scrollLeft = Math.max(0, graphX * zoom - container.clientWidth / 2);
      container.scrollTop = Math.max(0, graphY * zoom - container.clientHeight / 2);
    };

    let dragging = false;
    mm.addEventListener('pointerdown', (e) => {
      dragging = true;
      mm.setPointerCapture(e.pointerId);
      jumpToClient(e.clientX, e.clientY);
    });
    mm.addEventListener('pointermove', (e) => {
      if (dragging) jumpToClient(e.clientX, e.clientY);
    });
    mm.addEventListener('pointerup', (e) => {
      dragging = false;
      try {
        mm.releasePointerCapture(e.pointerId);
      } catch {
        // ignore
      }
    });
  }

  _applyVisualFlags(opts) {
    if (!opts) return;
    if (opts.theme) {
      document.documentElement.setAttribute('data-theme', opts.theme);
    }
    if (typeof opts.showShapes === 'boolean') {
      this.currentShowShapes = opts.showShapes;
      document.body.classList.toggle('hide-edge-labels', !opts.showShapes);
    }
    if (typeof opts.showMinimap === 'boolean') {
      this.currentShowMinimap = opts.showMinimap;
      const wrap = document.getElementById('oxlab-minimap-wrap');
      if (wrap) wrap.classList.toggle('hidden', !opts.showMinimap);
    }
    this._scheduleMinimapRedraw();
  }

  async loadModel(msg) {
    const seq = ++this.loadSeq;
    if (this.abortCtrl) {
      this.abortCtrl.abort();
    }
    this.abortCtrl = new AbortController();

    this.currentModelId = msg.modelId;
    this.currentUrl = msg.url;
    this.currentFilename = msg.filename || 'model.onnx';
    this.currentNodeIndexMap = msg.nodeIndexMap || null;

    if (msg.options) {
      if (typeof msg.options.weights === 'boolean') this.view._options.weights = msg.options.weights;
      if (typeof msg.options.attributes === 'boolean') this.view._options.attributes = msg.options.attributes;
      if (typeof msg.options.names === 'boolean') this.view._options.names = msg.options.names;
      this._applyVisualFlags(msg.options);
    }

    const t0 = performance.now();
    try {
      const resp = await fetch(msg.url, { signal: this.abortCtrl.signal });
      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status} loading graph binary`);
      }
      const buf = await resp.arrayBuffer();
      if (seq !== this.loadSeq) return;
      const fetchMs = performance.now() - t0;

      const tRender0 = performance.now();
      const context = new OxlabFetchContext(this.currentFilename, new Uint8Array(buf), this.host);
      await this.view.open(context);
      if (seq !== this.loadSeq) return;
      const renderMs = performance.now() - tRender0;

      this._rebuildNodeMapping();
      this._applyVisualFlags(msg.options);
      this._collectMinimapGeometry();

      if (msg.focusNodeId) {
        this.selectNode(msg.focusNodeId, true);
      } else {
        this.focusInput();
      }

      if (Array.isArray(msg.highlightNodeIds) && msg.highlightNodeIds.length > 0) {
        this.highlightHits(msg.highlightNodeIds);
      }

      const memInfo = performance && performance.memory ? Math.round((performance.memory.usedJSHeapSize / (1024 * 1024)) * 10) / 10 : null;
      postToParent({
        type: 'netron:model-loaded',
        modelId: msg.modelId,
        viewMode: msg.viewMode || 'full',
        netronRenderedNodes: this.nodeIdToKey.size,
        metrics: {
          fetchMs: Math.round(fetchMs * 10) / 10,
          parseLayoutRenderMs: Math.round(renderMs * 10) / 10,
          jsHeapMB: memInfo,
        },
      });
    } catch (err) {
      if (err && err.name === 'AbortError') return;
      const errMsg = err instanceof Error ? err.message : String(err);
      postToParent({ type: 'netron:error', message: errMsg, modelId: msg.modelId });
    }
  }

  closeModel() {
    this.loadSeq++;
    if (this.abortCtrl) {
      this.abortCtrl.abort();
      this.abortCtrl = null;
    }
    this.nodeIdToKey.clear();
    this.nodeIdToElement.clear();
    this.keyToNodeId.clear();
    this.minimapNodes = [];
    if (this.view._worker) {
      this.view._worker.cancel(true);
    }
    this.view.target = null;
    this.view.model = null;
    this.view._path = [];
    const targetEl = document.getElementById('target');
    if (targetEl) {
      while (targetEl.lastChild) targetEl.removeChild(targetEl.lastChild);
    }
    const mm = document.getElementById('oxlab-minimap');
    if (mm) mm.getContext('2d')?.clearRect(0, 0, mm.width, mm.height);
  }

  selectNode(nodeId, focus = false) {
    const target = this.view._target;
    if (!target || !nodeId) return;
    const key = this.nodeIdToKey.get(nodeId);
    if (!key) return;
    const elements = target.select([key], 'oxlab-sync');
    if (focus && elements && elements.length > 0) {
      this._centerElements(elements);
    }
    this._scheduleMinimapRedraw();
  }

  focusNode(nodeId) {
    this.selectNode(nodeId, true);
  }

  highlightHits(nodeIds) {
    const canvas = document.getElementById('canvas');
    if (!canvas) return;
    for (const prev of canvas.querySelectorAll('.oxlab-search-hit')) {
      prev.classList.remove('oxlab-search-hit');
    }
    for (const nid of nodeIds || []) {
      const el = this.nodeIdToElement.get(nid);
      if (el) {
        el.classList.add('oxlab-search-hit');
      }
    }
  }

  _centerElements(elements) {
    const container = document.getElementById('target');
    if (!container || !elements || elements.length === 0) return;
    const bounds = container.getBoundingClientRect();
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (const el of elements) {
      const r = el.getBoundingClientRect();
      minX = Math.min(minX, r.left);
      maxX = Math.max(maxX, r.right);
      minY = Math.min(minY, r.top);
      maxY = Math.max(maxY, r.bottom);
    }
    const cx = (minX + maxX) / 2;
    const cy = (minY + maxY) / 2;
    const left = Math.max(0, container.scrollLeft + (cx - bounds.left) - bounds.width / 2);
    const top = Math.max(0, container.scrollTop + (cy - bounds.top) - bounds.height / 2);
    const dist = Math.hypot(left - container.scrollLeft, top - container.scrollTop);
    container.scrollTo({ left, top, behavior: dist > 1200 ? 'auto' : 'smooth' });
  }

  focusInput() {
    const canvas = document.getElementById('canvas');
    const container = document.getElementById('target');
    if (!canvas || !container) return;
    let inputs = Array.from(canvas.getElementsByClassName('graph-input') || []);
    if (inputs.length === 0) {
      inputs = Array.from(canvas.getElementsByClassName('graph-node') || []).slice(0, 1);
    }
    if (inputs.length > 0) {
      this._centerElements([inputs[0]]);
    } else {
      container.scrollTo({ left: 0, top: 0, behavior: 'auto' });
    }
    this._scheduleMinimapRedraw();
  }

  focusOutput() {
    const canvas = document.getElementById('canvas');
    if (!canvas) return;
    const outputs = Array.from(canvas.getElementsByClassName('graph-output') || []);
    if (outputs.length > 0) {
      this._centerElements([outputs[outputs.length - 1]]);
    }
    this._scheduleMinimapRedraw();
  }

  zoomIn() {
    if (this.view._target) {
      this.view._target.zoom = Math.min(1.4, (this.view._target.zoom || 1) * 1.15);
      this._scheduleMinimapRedraw();
    }
  }

  zoomOut() {
    const target = this.view._target;
    if (!target) return;
    const next = (target.zoom || 1) * 0.85;
    if (next < 0.15) {
      this._applyArbitraryZoom(Math.max(0.03, next));
    } else {
      target.zoom = next;
    }
    this._scheduleMinimapRedraw();
  }

  resetZoom() {
    if (this.view._target) {
      this.view._target.zoom = 1;
      this._scheduleMinimapRedraw();
    }
  }

  fitView() {
    const container = document.getElementById('target');
    const target = this.view._target;
    if (!container || !target) return;
    const fitZoom = Math.min(
      (container.clientWidth - 24) / Math.max(1, target._width),
      (container.clientHeight - 24) / Math.max(1, target._height),
      1
    );
    this._applyArbitraryZoom(Math.max(0.02, fitZoom));
    container.scrollTo({ left: 0, top: 0, behavior: 'auto' });
    this._scheduleMinimapRedraw();
  }

  _applyArbitraryZoom(zoom) {
    const container = document.getElementById('target');
    const canvas = document.getElementById('canvas');
    const target = this.view._target;
    if (!container || !canvas || !target) return;
    canvas.style.width = `${zoom * target._width}px`;
    canvas.style.height = `${zoom * target._height}px`;
    target._zoom = zoom;
  }

  async setOptions(opts) {
    const needLayoutReload =
      (typeof opts.weights === 'boolean' && opts.weights !== this.view._options.weights) ||
      (typeof opts.attributes === 'boolean' && opts.attributes !== this.view._options.attributes) ||
      (typeof opts.names === 'boolean' && opts.names !== this.view._options.names);

    if (typeof opts.weights === 'boolean') this.view._options.weights = opts.weights;
    if (typeof opts.attributes === 'boolean') this.view._options.attributes = opts.attributes;
    if (typeof opts.names === 'boolean') this.view._options.names = opts.names;
    this._applyVisualFlags(opts);

    if (needLayoutReload && this.view._model && this.view._path.length > 0) {
      const container = document.getElementById('target');
      const prevZoom = this.view._target ? this.view._target._zoom : 1;
      const prevScrollLeft = container ? container.scrollLeft : 0;
      const prevScrollTop = container ? container.scrollTop : 0;
      let selectedNodeId = null;
      if (this.view._target && this.view._target._selection) {
        for (const sel of this.view._target._selection) {
          if (sel?.value) {
            selectedNodeId = this._resolveBackendNodeId(sel.value);
            if (selectedNodeId) break;
          }
        }
      }
      await this.view._updateTarget(this.view._model, this.view._path);
      this._rebuildNodeMapping();
      this._applyVisualFlags(opts);
      this._collectMinimapGeometry();
      if (this.view._target && prevZoom !== 1) {
        if (prevZoom < 0.15) this._applyArbitraryZoom(prevZoom);
        else this.view._target.zoom = prevZoom;
      }
      if (container) {
        container.scrollLeft = prevScrollLeft;
        container.scrollTop = prevScrollTop;
      }
      if (selectedNodeId) {
        this.selectNode(selectedNodeId, false);
      }
      postToParent({ type: 'netron:options-reloaded', modelId: this.currentModelId });
    }
  }
}

const controller = new OxlabNetronController();
window.__oxlabNetron = controller;

window.addEventListener('message', (ev) => {
  const msg = ev.data;
  if (!msg || typeof msg !== 'object' || !msg.type) return;
  if (!controller.ready && msg.type !== 'ping') return;

  switch (msg.type) {
    case 'oxlab:load-model':
      controller.loadModel(msg);
      break;
    case 'oxlab:close-model':
      controller.closeModel();
      break;
    case 'oxlab:select-node':
      controller.selectNode(msg.nodeId, Boolean(msg.focus));
      break;
    case 'oxlab:focus-node':
      controller.focusNode(msg.nodeId);
      break;
    case 'oxlab:highlight-hits':
      controller.highlightHits(msg.nodeIds || []);
      break;
    case 'oxlab:set-options':
      controller.setOptions(msg.options || {});
      break;
    case 'oxlab:zoom-in':
      controller.zoomIn();
      break;
    case 'oxlab:zoom-out':
      controller.zoomOut();
      break;
    case 'oxlab:reset-zoom':
      controller.resetZoom();
      break;
    case 'oxlab:fit-view':
      controller.fitView();
      break;
    case 'oxlab:focus-input':
      controller.focusInput();
      break;
    case 'oxlab:focus-output':
      controller.focusOutput();
      break;
    default:
      break;
  }
});

controller.init().catch((err) => {
  console.error('[oxlab-netron] init failed:', err);
  postToParent({ type: 'netron:error', message: String(err), fatal: true });
});
