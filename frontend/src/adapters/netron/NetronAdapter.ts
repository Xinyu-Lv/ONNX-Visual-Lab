import { api } from "../../api/client";
import type {
  GraphNodeDTO,
  GraphPayload,
  GraphViewMode,
  ModelAttrInfo,
  NodeDetailDTO,
  NodeSearchHit,
  TensorDetailDTO,
} from "../../types/onnx";

export interface NetronDisplayOptions {
  weights: boolean;
  attributes: boolean;
  names: boolean;
  showShapes: boolean;
  theme: "light" | "dark";
  showMinimap: boolean;
}

export interface NetronNodeSelectedEvent {
  nodeId: string | null;
  opType: string;
  name: string;
  inputs: string[];
  outputs: string[];
}

export interface NetronTensorSelectedEvent {
  tensorName: string;
  fromNodeId: string | null;
  toNodeIds: string[];
  shape: (number | string)[] | null;
  dtype: string;
}

export interface NetronModelLoadedEvent {
  modelId: string;
  viewMode: GraphViewMode;
  netronRenderedNodes: number;
  metrics: {
    fetchMs: number;
    parseLayoutRenderMs: number;
    jsHeapMB: number | null;
  };
}

export interface NetronShortcutEvent {
  key: string;
  code: string;
  ctrlKey: boolean;
  metaKey: boolean;
  shiftKey: boolean;
  altKey: boolean;
}

export interface LoadModelParams {
  modelId: string;
  filename: string;
  graph: GraphPayload;
  viewMode: GraphViewMode;
  hops: number;
  hideConstants: boolean;
  focusNodeId?: string | null;
  highlightNodeIds?: string[];
  options: NetronDisplayOptions;
}

/**
 * Bidirectional adapter isolating ONNX Visual Lab from Netron's private DOM/internals.
 * Implements the unified Model Explorer graph interface (loadModel, closeModel, getGraph,
 * getNodes, getNodeById, getNodeAttributes, getTensorInfo, selectNode, highlightNode,
 * focusNode, searchNodes, getUpstreamNodes, getDownstreamNodes, zoom/fit/focus controls,
 * and typed event listeners).
 */
export class NetronAdapter {
  private iframe: HTMLIFrameElement | null = null;
  private isReady = false;
  private pendingCommands: Record<string, unknown>[] = [];
  private activeModelId: string | null = null;
  private cachedGraph: GraphPayload | null = null;

  private nodeSelectedListeners = new Set<(ev: NetronNodeSelectedEvent) => void>();
  private tensorSelectedListeners = new Set<(ev: NetronTensorSelectedEvent) => void>();
  private modelLoadedListeners = new Set<(ev: NetronModelLoadedEvent) => void>();
  private shortcutListeners = new Set<(ev: NetronShortcutEvent) => void>();
  private errorListeners = new Set<(msg: string) => void>();

  private messageHandler = (ev: MessageEvent) => {
    if (!this.iframe || ev.source !== this.iframe.contentWindow) return;
    const data = ev.data;
    if (!data || typeof data !== "object" || !data.type) return;

    switch (data.type) {
      case "netron:ready":
        this.isReady = true;
        while (this.pendingCommands.length > 0) {
          const cmd = this.pendingCommands.shift()!;
          this.post(cmd);
        }
        break;
      case "netron:node-selected":
        this.nodeSelectedListeners.forEach((cb) => cb(data as NetronNodeSelectedEvent));
        break;
      case "netron:tensor-selected":
        this.tensorSelectedListeners.forEach((cb) => cb(data as NetronTensorSelectedEvent));
        break;
      case "netron:model-loaded":
        this.modelLoadedListeners.forEach((cb) => cb(data as NetronModelLoadedEvent));
        break;
      case "netron:shortcut":
        this.shortcutListeners.forEach((cb) => cb(data as NetronShortcutEvent));
        break;
      case "netron:error":
        this.errorListeners.forEach((cb) => cb(String(data.message || "Netron viewer error")));
        break;
      default:
        break;
    }
  };

  constructor() {
    window.addEventListener("message", this.messageHandler);
  }

  attachIframe(el: HTMLIFrameElement | null): void {
    if (this.iframe === el) return;
    this.iframe = el;
    this.isReady = false;
  }

  dispose(): void {
    window.removeEventListener("message", this.messageHandler);
    this.closeModel();
    this.nodeSelectedListeners.clear();
    this.tensorSelectedListeners.clear();
    this.modelLoadedListeners.clear();
    this.shortcutListeners.clear();
    this.errorListeners.clear();
  }

  private post(cmd: Record<string, unknown>): void {
    if (!this.iframe || !this.iframe.contentWindow || !this.isReady) {
      if (cmd.type === "oxlab:load-model") {
        // Keep only the latest pending loadModel command before viewer readiness
        this.pendingCommands = this.pendingCommands.filter((c) => c.type !== "oxlab:load-model");
      }
      this.pendingCommands.push(cmd);
      return;
    }
    this.iframe.contentWindow.postMessage(cmd, "*");
  }

  async loadModel(params: LoadModelParams): Promise<void> {
    this.activeModelId = params.modelId;
    this.cachedGraph = params.graph;
    const onnxUrl = api.getNetronGraphUrl(params.modelId, {
      view_mode: params.viewMode,
      center_node_id: params.focusNodeId ?? params.graph.center_node_id,
      hops: params.hops,
      hide_constants: params.hideConstants,
    });
    const nodeIndexMap = {
      output_to_node_id: params.graph.output_to_node_id || {},
      nodes: params.graph.nodes
        .filter((n) => !n.is_io)
        .map((n) => ({
          node_id: n.node_id,
          op_type: n.op_type,
          name: n.name,
          inputs: n.inputs,
          outputs: n.outputs,
        })),
    };
    this.post({
      type: "oxlab:load-model",
      modelId: params.modelId,
      url: onnxUrl,
      filename: params.filename,
      viewMode: params.viewMode,
      nodeIndexMap,
      focusNodeId: params.focusNodeId ?? null,
      highlightNodeIds: params.highlightNodeIds || [],
      options: params.options,
    });
  }

  closeModel(): void {
    this.activeModelId = null;
    this.cachedGraph = null;
    if (this.iframe && this.isReady) {
      this.post({ type: "oxlab:close-model" });
    }
  }

  getGraph(): GraphPayload | null {
    return this.cachedGraph;
  }

  getNodes(): GraphNodeDTO[] {
    return this.cachedGraph ? this.cachedGraph.nodes.filter((n) => !n.is_io) : [];
  }

  async getNodeById(nodeId: string, lang?: string): Promise<NodeDetailDTO | null> {
    if (!this.activeModelId) return null;
    return api.getNodeDetail(this.activeModelId, nodeId, lang);
  }

  async getNodeAttributes(nodeId: string, lang?: string): Promise<ModelAttrInfo[]> {
    const detail = await this.getNodeById(nodeId, lang);
    return detail ? detail.attributes : [];
  }

  async getTensorInfo(tensorName: string, lang?: string): Promise<TensorDetailDTO | null> {
    if (!this.activeModelId) return null;
    return api.getTensorDetail(this.activeModelId, tensorName, lang);
  }

  selectNode(nodeId: string, focus = false): void {
    this.post({ type: "oxlab:select-node", nodeId, focus });
  }

  highlightNode(nodeIds: string[]): void {
    this.post({ type: "oxlab:highlight-hits", nodeIds });
  }

  focusNode(nodeId: string): void {
    this.post({ type: "oxlab:focus-node", nodeId });
  }

  async searchNodes(query: string): Promise<NodeSearchHit[]> {
    if (!this.activeModelId) return [];
    const res = await api.searchModelNodes(this.activeModelId, query);
    return res.hits;
  }

  getUpstreamNodes(nodeId: string): string[] {
    if (!this.cachedGraph) return [];
    return this.cachedGraph.edges
      .filter((e) => e.target === nodeId && e.source.startsWith("node_"))
      .map((e) => e.source);
  }

  getDownstreamNodes(nodeId: string): string[] {
    if (!this.cachedGraph) return [];
    return this.cachedGraph.edges
      .filter((e) => e.source === nodeId && e.target.startsWith("node_"))
      .map((e) => e.target);
  }

  setDisplayOptions(options: Partial<NetronDisplayOptions>): void {
    this.post({ type: "oxlab:set-options", options });
  }

  fitView(): void {
    this.post({ type: "oxlab:fit-view" });
  }

  zoomIn(): void {
    this.post({ type: "oxlab:zoom-in" });
  }

  zoomOut(): void {
    this.post({ type: "oxlab:zoom-out" });
  }

  resetView(): void {
    this.post({ type: "oxlab:reset-zoom" });
  }

  focusInput(): void {
    this.post({ type: "oxlab:focus-input" });
  }

  focusOutput(): void {
    this.post({ type: "oxlab:focus-output" });
  }

  focusSelected(nodeId: string | null): void {
    if (nodeId) this.focusNode(nodeId);
  }

  onNodeSelected(cb: (ev: NetronNodeSelectedEvent) => void): () => void {
    this.nodeSelectedListeners.add(cb);
    return () => this.nodeSelectedListeners.delete(cb);
  }

  onTensorSelected(cb: (ev: NetronTensorSelectedEvent) => void): () => void {
    this.tensorSelectedListeners.add(cb);
    return () => this.tensorSelectedListeners.delete(cb);
  }

  onModelLoaded(cb: (ev: NetronModelLoadedEvent) => void): () => void {
    this.modelLoadedListeners.add(cb);
    return () => this.modelLoadedListeners.delete(cb);
  }

  onShortcut(cb: (ev: NetronShortcutEvent) => void): () => void {
    this.shortcutListeners.add(cb);
    return () => this.shortcutListeners.delete(cb);
  }

  onError(cb: (msg: string) => void): () => void {
    this.errorListeners.add(cb);
    return () => this.errorListeners.delete(cb);
  }
}
