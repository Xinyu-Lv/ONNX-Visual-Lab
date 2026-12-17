import type {
  CatalogOperator,
  CatalogSearchHit,
  CategorySummary,
  CoverageSummary,
  GraphPayload,
  GraphViewMode,
  ModelSummary,
  NodeDetailDTO,
  NodeSearchHit,
  SampleModelItem,
  SimulationResult,
  TeachingAdaptationDTO,
  TensorData,
  TensorDetailDTO,
  TensorRole,
} from "../types/onnx";

function activeLang(explicit?: string): string {
  if (explicit) return explicit;
  try {
    const params = new URLSearchParams(window.location.search);
    const q = params.get("lang");
    if (q) return q.toLowerCase().startsWith("en") ? "en" : "zh-CN";
    const saved = localStorage.getItem("oxlab_lang");
    if (saved === "en" || saved === "zh-CN") return saved;
  } catch {
    // ignore
  }
  return "zh-CN";
}

async function requestJson<T>(url: string, init?: RequestInit, lang?: string): Promise<T> {
  const effLang = activeLang(lang);
  const headers = new Headers(init?.headers || {});
  if (!headers.has("X-Lang")) {
    headers.set("X-Lang", effLang);
  }
  const resp = await fetch(url, { ...init, headers });
  if (!resp.ok) {
    let detail = effLang === "en" ? `Request failed (${resp.status})` : `请求失败 (${resp.status})`;
    try {
      const data = await resp.json();
      if (data?.detail) detail = String(data.detail);
    } catch {
      // ignore parse error
    }
    throw new Error(detail);
  }
  return resp.json() as Promise<T>;
}

export const api = {
  getCatalog(params?: { category?: string; opset?: number; support_status?: string; lang?: string }) {
    const sp = new URLSearchParams();
    if (params?.category) sp.set("category", params.category);
    if (params?.opset) sp.set("opset", String(params.opset));
    if (params?.support_status) sp.set("support_status", params.support_status);
    if (params?.lang) sp.set("lang", params.lang);
    const qs = sp.toString();
    return requestJson<{ coverage_summary?: CoverageSummary; categories: CategorySummary[]; total: number; operators: CatalogOperator[] }>(
      `/api/catalog${qs ? `?${qs}` : ""}`,
      undefined,
      params?.lang
    );
  },

  searchCatalog(params: { q?: string; category?: string; opset?: number; support_status?: string; limit?: number; lang?: string }) {
    const sp = new URLSearchParams();
    if (params.q !== undefined) sp.set("q", params.q);
    if (params.category) sp.set("category", params.category);
    if (params.opset) sp.set("opset", String(params.opset));
    if (params.support_status) sp.set("support_status", params.support_status);
    if (params.limit) sp.set("limit", String(params.limit));
    if (params.lang) sp.set("lang", params.lang);
    return requestJson<{ query: string; total: number; hits: CatalogSearchHit[] }>(
      `/api/catalog/search?${sp.toString()}`,
      undefined,
      params.lang
    );
  },

  getOperatorSchema(opType: string, domain = "", opset?: number, lang?: string) {
    const sp = new URLSearchParams();
    if (domain) sp.set("domain", domain);
    if (opset) sp.set("opset", String(opset));
    if (lang) sp.set("lang", lang);
    const qs = sp.toString();
    return requestJson<CatalogOperator>(
      `/api/catalog/${encodeURIComponent(opType)}${qs ? `?${qs}` : ""}`,
      undefined,
      lang
    );
  },

  getDefaultSimulation(opType: string, presetId?: string, lang?: string) {
    const sp = new URLSearchParams();
    if (presetId) sp.set("preset_id", presetId);
    if (lang) sp.set("lang", lang);
    const qs = sp.toString();
    return requestJson<SimulationResult>(
      `/api/lab/default/${encodeURIComponent(opType)}${qs ? `?${qs}` : ""}`,
      undefined,
      lang
    );
  },

  simulateOperator(
    payload: {
      op_type: string;
      preset_id?: string | null;
      opset?: number;
      attrs?: Record<string, unknown>;
      inputs?: TensorData[];
    },
    lang?: string
  ) {
    return requestJson<SimulationResult>(
      "/api/lab/simulate",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      },
      lang
    );
  },

  generateTensor(
    payload: {
      name: string;
      shape: number[];
      dtype: string;
      role: TensorRole;
      mode: string;
      seed: number;
      low?: number;
      high?: number;
    },
    lang?: string
  ) {
    return requestJson<TensorData>(
      "/api/lab/generate_tensor",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      },
      lang
    );
  },

  listSamples() {
    return requestJson<{ samples: SampleModelItem[] }>("/api/model/samples");
  },

  openSampleModel(sampleName: string, lang?: string) {
    return requestJson<ModelSummary>(
      `/api/model/open_sample/${encodeURIComponent(sampleName)}`,
      { method: "POST" },
      lang
    );
  },

  openLocalModelPath(path: string, lang?: string, signal?: AbortSignal) {
    return requestJson<ModelSummary>(
      "/api/model/open_local_path",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ path }),
        signal,
      },
      lang
    );
  },

  uploadModelWithProgress(
    files: FileList | File[],
    opts?: {
      lang?: string;
      onProgress?: (pct: number) => void;
      onServerParsing?: () => void;
      signal?: AbortSignal;
    }
  ): Promise<ModelSummary> {
    const effLang = activeLang(opts?.lang);
    const fd = new FormData();
    Array.from(files).forEach((f) => fd.append("files", f));

    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", `/api/model/upload?lang=${encodeURIComponent(effLang)}`);
      xhr.setRequestHeader("X-Lang", effLang);

      const onAbort = () => {
        xhr.abort();
      };
      if (opts?.signal) {
        if (opts.signal.aborted) {
          reject(new DOMException("Aborted", "AbortError"));
          return;
        }
        opts.signal.addEventListener("abort", onAbort, { once: true });
      }

      xhr.upload.onprogress = (ev) => {
        if (ev.lengthComputable && ev.total > 0) {
          const pct = Math.min(100, Math.round((ev.loaded / ev.total) * 100));
          opts?.onProgress?.(pct);
          if (pct >= 100) {
            opts?.onServerParsing?.();
          }
        }
      };
      xhr.upload.onload = () => {
        opts?.onProgress?.(100);
        opts?.onServerParsing?.();
      };

      xhr.onload = () => {
        opts?.signal?.removeEventListener("abort", onAbort);
        if (xhr.status >= 200 && xhr.status < 300) {
          try {
            resolve(JSON.parse(xhr.responseText) as ModelSummary);
          } catch {
            reject(new Error(effLang === "en" ? "Invalid response from server." : "服务器返回格式异常。"));
          }
        } else {
          let detail = effLang === "en" ? `Failed (${xhr.status})` : `请求失败 (${xhr.status})`;
          try {
            const parsed = JSON.parse(xhr.responseText);
            if (parsed?.detail) detail = String(parsed.detail);
          } catch {
            // ignore
          }
          reject(new Error(detail));
        }
      };

      xhr.onerror = () => {
        opts?.signal?.removeEventListener("abort", onAbort);
        reject(new Error(effLang === "en" ? "Local server connection error." : "本地服务连接失败。"));
      };

      xhr.onabort = () => {
        opts?.signal?.removeEventListener("abort", onAbort);
        reject(new DOMException("Aborted", "AbortError"));
      };

      xhr.send(fd);
    });
  },

  getModelSummary(modelId: string, lang?: string) {
    return requestJson<ModelSummary>(`/api/model/${encodeURIComponent(modelId)}/summary`, undefined, lang);
  },

  getModelGraph(
    modelId: string,
    params?: { center_node_id?: string; hops?: number; hide_constants?: boolean; view_mode?: GraphViewMode; lang?: string }
  ) {
    const sp = new URLSearchParams();
    if (params?.center_node_id) sp.set("center_node_id", params.center_node_id);
    if (params?.hops) sp.set("hops", String(params.hops));
    if (params?.hide_constants !== undefined) sp.set("hide_constants", String(params.hide_constants));
    if (params?.view_mode) sp.set("view_mode", params.view_mode);
    if (params?.lang) sp.set("lang", params.lang);
    return requestJson<GraphPayload>(
      `/api/model/${encodeURIComponent(modelId)}/graph?${sp.toString()}`,
      undefined,
      params?.lang
    );
  },

  searchModelNodes(modelId: string, q: string, lang?: string) {
    return requestJson<{ query: string; total: number; hits: NodeSearchHit[] }>(
      `/api/model/${encodeURIComponent(modelId)}/search?q=${encodeURIComponent(q)}`,
      undefined,
      lang
    );
  },

  inferModelShapes(modelId: string, inputOverrides: Record<string, number[]>, lang?: string) {
    return requestJson<{ ok: boolean; message_zh: string; summary: ModelSummary }>(
      `/api/model/${encodeURIComponent(modelId)}/infer_shapes`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ input_overrides: inputOverrides }),
      },
      lang
    );
  },

  teachModelNode(modelId: string, nodeId: string, lang?: string) {
    return requestJson<{ node_detail: NodeDetailDTO; teaching: TeachingAdaptationDTO }>(
      `/api/model/${encodeURIComponent(modelId)}/node/${encodeURIComponent(nodeId)}/teach`,
      { method: "POST" },
      lang
    );
  },

  getNodeDetail(modelId: string, nodeId: string, lang?: string) {
    return requestJson<NodeDetailDTO>(
      `/api/model/${encodeURIComponent(modelId)}/node/${encodeURIComponent(nodeId)}`,
      undefined,
      lang
    );
  },

  getTensorDetail(modelId: string, tensorName: string, lang?: string) {
    return requestJson<TensorDetailDTO>(
      `/api/model/${encodeURIComponent(modelId)}/tensor/${encodeURIComponent(tensorName)}`,
      undefined,
      lang
    );
  },

  getNetronGraphUrl(
    modelId: string,
    params?: { view_mode?: GraphViewMode; center_node_id?: string | null; hops?: number; hide_constants?: boolean }
  ) {
    const sp = new URLSearchParams();
    if (params?.view_mode) sp.set("view_mode", params.view_mode);
    if (params?.center_node_id) sp.set("center_node_id", params.center_node_id);
    if (params?.hops) sp.set("hops", String(params.hops));
    if (params?.hide_constants !== undefined) sp.set("hide_constants", String(params.hide_constants));
    return `/api/model/${encodeURIComponent(modelId)}/onnx_graph?${sp.toString()}`;
  },

  closeModel(modelId: string) {
    return fetch(`/api/model/${encodeURIComponent(modelId)}`, { method: "DELETE" }).catch(() => {});
  },
};
