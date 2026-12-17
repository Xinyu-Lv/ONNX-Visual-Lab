import React, { useEffect, useRef, useState } from "react";
import {
  Search,
  ChevronUp,
  ChevronDown,
  EyeOff,
  Eye,
  Network,
  Focus,
  SlidersHorizontal,
  ArrowDownToLine,
  ArrowUpFromLine,
  Crosshair,
  Maximize2,
  Minimize2,
  X,
} from "lucide-react";
import type { GraphPayload, GraphViewMode, NodeSearchHit, TensorDetailDTO } from "../types/onnx";
import { useI18n } from "../i18n";
import {
  NetronAdapter,
  type NetronDisplayOptions,
  type NetronModelLoadedEvent,
  type NetronShortcutEvent,
} from "../adapters/netron/NetronAdapter";

interface ModelGraphCanvasProps {
  graph: GraphPayload | null;
  filename: string;
  graphViewMode: GraphViewMode;
  onChangeGraphViewMode: (m: GraphViewMode) => void;
  selectedNodeId: string | null;
  focusNodeTick: number;
  onSelectNode: (nodeId: string, fromViewerClick?: boolean) => void;
  onSelectTensor: (tensorName: string) => void;
  selectedTensor: TensorDetailDTO | null;
  onClearSelectedTensor: () => void;
  searchQuery: string;
  onSearchQueryChange: (q: string) => void;
  searchHits: NodeSearchHit[];
  activeHitIndex: number;
  onStepHit: (delta: number) => void;
  hideConstants: boolean;
  onToggleHideConstants: () => void;
  hops: number;
  onChangeHops: (h: number) => void;
  onResetGraphCenter: () => void;
  displayOptions: NetronDisplayOptions;
  onChangeDisplayOptions: (patch: Partial<NetronDisplayOptions>) => void;
  externalActionTick: { type: "zoom_in" | "zoom_out" | "fit" | "reset_zoom" | null; seq: number };
  onViewerShortcut?: (ev: NetronShortcutEvent) => void;
  onViewerError?: (msg: string) => void;
  onModelLoadedMetrics?: (ev: NetronModelLoadedEvent) => void;
}

const PRESET_HOPS = [1, 2, 3, 5, 10, 20];

function formatBytes(bytes: number | null | undefined): string {
  if (bytes === null || bytes === undefined) return "Unknown";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export const ModelGraphCanvas: React.FC<ModelGraphCanvasProps> = ({
  graph,
  filename,
  graphViewMode,
  onChangeGraphViewMode,
  selectedNodeId,
  focusNodeTick,
  onSelectNode,
  onSelectTensor,
  selectedTensor,
  onClearSelectedTensor,
  searchQuery,
  onSearchQueryChange,
  searchHits,
  activeHitIndex,
  onStepHit,
  hideConstants,
  onToggleHideConstants,
  hops,
  onChangeHops,
  onResetGraphCenter,
  displayOptions,
  onChangeDisplayOptions,
  externalActionTick,
  onViewerShortcut,
  onViewerError,
  onModelLoadedMetrics,
}) => {
  const { t } = useI18n();
  const iframeRef = useRef<HTMLIFrameElement | null>(null);
  const adapterRef = useRef<NetronAdapter | null>(null);
  if (!adapterRef.current) {
    adapterRef.current = new NetronAdapter();
  }

  const [displayMenuOpen, setDisplayMenuOpen] = useState(false);
  const [graphFullscreen, setGraphFullscreen] = useState(false);
  const [customMode, setCustomMode] = useState<boolean>(() => !PRESET_HOPS.includes(hops));
  const [customHopsText, setCustomHopsText] = useState<string>(() => String(hops));
  const [loadMetrics, setLoadMetrics] = useState<NetronModelLoadedEvent | null>(null);

  const lastLoadedKeyRef = useRef<string>("");
  const prevModelIdRef = useRef<string | null>(null);

  const callbacksRef = useRef({
    onSelectNode,
    onSelectTensor,
    onViewerShortcut,
    onViewerError,
    onModelLoadedMetrics,
  });
  callbacksRef.current = {
    onSelectNode,
    onSelectTensor,
    onViewerShortcut,
    onViewerError,
    onModelLoadedMetrics,
  };

  useEffect(() => {
    setCustomHopsText(String(hops));
    if (!PRESET_HOPS.includes(hops)) {
      setCustomMode(true);
    }
  }, [hops]);

  // Wire NetronAdapter event bridge once
  useEffect(() => {
    const adapter = adapterRef.current!;
    if (iframeRef.current) {
      adapter.attachIframe(iframeRef.current);
    }
    const unsubNode = adapter.onNodeSelected((ev) => {
      if (ev.nodeId) {
        callbacksRef.current.onSelectNode(ev.nodeId, true);
      }
    });
    const unsubTensor = adapter.onTensorSelected((ev) => {
      if (ev.tensorName) {
        callbacksRef.current.onSelectTensor(ev.tensorName);
      }
    });
    const unsubLoaded = adapter.onModelLoaded((ev) => {
      setLoadMetrics(ev);
      callbacksRef.current.onModelLoadedMetrics?.(ev);
    });
    const unsubShortcut = adapter.onShortcut((ev) => {
      callbacksRef.current.onViewerShortcut?.(ev);
    });
    const unsubErr = adapter.onError((msg) => {
      callbacksRef.current.onViewerError?.(msg);
    });
    return () => {
      unsubNode();
      unsubTensor();
      unsubLoaded();
      unsubShortcut();
      unsubErr();
      adapter.dispose();
      adapterRef.current = null;
    };
  }, []);

  // Trigger Netron loadModel ONLY when graph topology / mode / constant-folding changes (never on lang / resize / search)
  useEffect(() => {
    const adapter = adapterRef.current;
    if (!adapter || !graph) return;

    const topologyKey =
      graph.view_mode === "neighborhood"
        ? `${graph.model_id}|nb|${graph.center_node_id || ""}|${graph.hops}|${graph.hide_constants}|${graph.displayed_op_nodes}`
        : `${graph.model_id}|full|${graph.hide_constants}|${graph.displayed_op_nodes}`;

    if (lastLoadedKeyRef.current === topologyKey) {
      return;
    }
    const isSameModel = prevModelIdRef.current === graph.model_id;
    lastLoadedKeyRef.current = topologyKey;
    prevModelIdRef.current = graph.model_id;
    setLoadMetrics(null);

    adapter.loadModel({
      modelId: graph.model_id,
      filename,
      graph,
      viewMode: graph.view_mode,
      hops: graph.hops,
      hideConstants: graph.hide_constants,
      // On initial open of a model -> focusNodeId=null so Netron lands at model top inputs at zoom=1!
      // When switching back/between modes on the SAME model -> keep & center selectedNodeId cleanly!
      focusNodeId: isSameModel ? selectedNodeId : null,
      highlightNodeIds: searchHits.map((h) => h.node_id),
      options: displayOptions,
    });
  }, [graph]);

  // Sync display options & theme smoothly without resetting selection/scroll
  useEffect(() => {
    adapterRef.current?.setDisplayOptions(displayOptions);
  }, [displayOptions]);

  // Sync search highlights
  useEffect(() => {
    adapterRef.current?.highlightNode(searchHits.map((h) => h.node_id));
  }, [searchHits]);

  // Sync selection / center-into-view when selectedNodeId or focusNodeTick changes
  useEffect(() => {
    if (!selectedNodeId || focusNodeTick === 0) return;
    adapterRef.current?.selectNode(selectedNodeId, true);
  }, [selectedNodeId, focusNodeTick]);

  // TopBar zoom/fit external actions
  useEffect(() => {
    if (!externalActionTick.type) return;
    const adapter = adapterRef.current;
    if (!adapter) return;
    if (externalActionTick.type === "zoom_in") adapter.zoomIn();
    if (externalActionTick.type === "zoom_out") adapter.zoomOut();
    if (externalActionTick.type === "fit") adapter.fitView();
    if (externalActionTick.type === "reset_zoom") adapter.resetView();
  }, [externalActionTick]);

  const handleApplyCustomHops = () => {
    const n = Math.trunc(Number(customHopsText));
    if (Number.isFinite(n) && n >= 1 && n <= 500) {
      onChangeHops(n);
    }
  };

  return (
    <div
      className="center-pane"
      style={
        graphFullscreen
          ? { position: "fixed", inset: 0, zIndex: 60, background: "var(--bg-canvas)" }
          : undefined
      }
    >
      {/* Top Floating Model Explorer Toolbar */}
      <div
        style={{
          position: "absolute",
          top: 10,
          left: 10,
          right: 10,
          zIndex: 15,
          display: "flex",
          flexWrap: "wrap",
          gap: 6,
          alignItems: "center",
          pointerEvents: "none",
        }}
      >
        {/* Graph Display Mode: Full Graph vs Neighborhood */}
        <div
          className="card"
          style={{
            pointerEvents: "auto",
            display: "flex",
            alignItems: "center",
            gap: 4,
            padding: "4px 6px",
            boxShadow: "var(--shadow-sm)",
          }}
        >
          <div className="segmented">
            <button
              data-testid="graph-mode-full"
              className={graphViewMode === "full" ? "active" : ""}
              onClick={() => onChangeGraphViewMode("full")}
              title={t("graphModeFullTip")}
            >
              <span style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                <Network size={12} /> {t("graphModeFull")}
              </span>
            </button>
            <button
              data-testid="graph-mode-neighborhood"
              className={graphViewMode === "neighborhood" ? "active" : ""}
              onClick={() => onChangeGraphViewMode("neighborhood")}
              title={t("graphModeNeighborhoodTip")}
            >
              <span style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                <Focus size={12} /> {t("graphModeNeighborhood")}
              </span>
            </button>
          </div>
        </div>

        {/* Search Input + Prev/Next */}
        <div
          className="card"
          style={{
            pointerEvents: "auto",
            display: "flex",
            alignItems: "center",
            gap: 6,
            padding: "4px 8px",
            boxShadow: "var(--shadow-sm)",
          }}
        >
          <Search size={13} color="var(--text-muted)" />
          <input
            data-testid="model-graph-search"
            className="input-box"
            style={{ width: 215, height: 24, border: "none", background: "transparent", padding: "0 4px" }}
            placeholder={t("modelSearchPlaceholder")}
            value={searchQuery}
            onChange={(e) => onSearchQueryChange(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") onStepHit(e.shiftKey ? -1 : 1);
            }}
          />
          {searchQuery.trim() && (
            <>
              <span className="mono" style={{ fontSize: 11, color: "var(--text-secondary)" }}>
                {searchHits.length > 0 ? `${activeHitIndex + 1}/${searchHits.length}` : "0/0"}
              </span>
              <button className="btn btn-icon" style={{ height: 22, width: 22 }} onClick={() => onStepHit(-1)} disabled={searchHits.length === 0} title={t("prevHit")}>
                <ChevronUp size={13} />
              </button>
              <button className="btn btn-icon" style={{ height: 22, width: 22 }} onClick={() => onStepHit(1)} disabled={searchHits.length === 0} title={t("nextHit")}>
                <ChevronDown size={13} />
              </button>
            </>
          )}
        </div>

        {/* Constant Toggle + Neighborhood Hops + Display Options + Quick Nav */}
        <div
          className="card"
          style={{
            pointerEvents: "auto",
            display: "flex",
            alignItems: "center",
            gap: 5,
            padding: "4px 7px",
            boxShadow: "var(--shadow-sm)",
            position: "relative",
          }}
        >
          <button className="btn" style={{ height: 24, fontSize: 11 }} onClick={onToggleHideConstants} data-testid="toggle-constants-btn">
            {hideConstants ? <EyeOff size={12} /> : <Eye size={12} />}
            {hideConstants ? t("constantsHidden") : t("constantsShown")}
          </button>

          {graphViewMode === "neighborhood" && (
            <>
              <span style={{ fontSize: 11, color: "var(--text-muted)" }}>{t("neighborhoodHops")}</span>
              <select
                data-testid="hops-select"
                className="select-box"
                style={{ height: 24 }}
                value={customMode ? "custom" : String(hops)}
                onChange={(e) => {
                  const val = e.target.value;
                  if (val === "custom") {
                    setCustomMode(true);
                  } else {
                    setCustomMode(false);
                    onChangeHops(Number(val));
                  }
                }}
              >
                {PRESET_HOPS.map((h) => (
                  <option key={h} value={String(h)}>{t("hopUnit", { h })}</option>
                ))}
                <option value="custom">{t("customHopsOption")}</option>
              </select>

              {customMode && (
                <div style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
                  <input
                    data-testid="custom-hops-input"
                    type="number"
                    min={1}
                    max={500}
                    className="input-box mono"
                    style={{ width: 56, height: 24, fontSize: 11 }}
                    placeholder={t("customHopsPlaceholder")}
                    value={customHopsText}
                    onChange={(e) => setCustomHopsText(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") handleApplyCustomHops();
                    }}
                  />
                  <button className="btn btn-primary" style={{ height: 24, fontSize: 11, padding: "0 8px" }} onClick={handleApplyCustomHops}>
                    {t("applyHops")}
                  </button>
                </div>
              )}

              <button className="btn" style={{ height: 24, fontSize: 11 }} onClick={onResetGraphCenter}>
                {t("backToEntry")}
              </button>
            </>
          )}

          {/* Display Options Popover */}
          <div style={{ position: "relative" }}>
            <button
              data-testid="display-options-btn"
              className={`btn ${displayMenuOpen ? "btn-primary" : ""}`}
              style={{ height: 24, fontSize: 11, padding: "0 8px" }}
              onClick={() => setDisplayMenuOpen((v) => !v)}
            >
              <SlidersHorizontal size={12} />
              {t("displayOptionsBtn")}
            </button>
            {displayMenuOpen && (
              <div
                className="card"
                style={{
                  position: "absolute",
                  top: "30px",
                  right: 0,
                  width: 235,
                  zIndex: 40,
                  padding: 8,
                  display: "flex",
                  flexDirection: "column",
                  gap: 6,
                  fontSize: 12,
                  boxShadow: "var(--shadow-md)",
                }}
              >
                <label style={{ display: "flex", alignItems: "center", gap: 6, cursor: "pointer" }}>
                  <input
                    type="checkbox"
                    checked={hideConstants}
                    onChange={onToggleHideConstants}
                  />
                  <span>{t("optConstantsFolded")}</span>
                </label>
                <label style={{ display: "flex", alignItems: "center", gap: 6, cursor: "pointer" }}>
                  <input
                    type="checkbox"
                    checked={displayOptions.weights}
                    onChange={(e) => onChangeDisplayOptions({ weights: e.target.checked })}
                  />
                  <span>{t("optWeights")}</span>
                </label>
                <label style={{ display: "flex", alignItems: "center", gap: 6, cursor: "pointer" }}>
                  <input
                    type="checkbox"
                    checked={displayOptions.attributes}
                    onChange={(e) => onChangeDisplayOptions({ attributes: e.target.checked })}
                  />
                  <span>{t("optAttributes")}</span>
                </label>
                <label style={{ display: "flex", alignItems: "center", gap: 6, cursor: "pointer" }}>
                  <input
                    type="checkbox"
                    checked={displayOptions.showShapes}
                    onChange={(e) => onChangeDisplayOptions({ showShapes: e.target.checked })}
                  />
                  <span>{t("optShapes")}</span>
                </label>
                <label style={{ display: "flex", alignItems: "center", gap: 6, cursor: "pointer" }}>
                  <input
                    type="checkbox"
                    checked={displayOptions.names}
                    onChange={(e) => onChangeDisplayOptions({ names: e.target.checked })}
                  />
                  <span>{t("optNames")}</span>
                </label>
                <label style={{ display: "flex", alignItems: "center", gap: 6, cursor: "pointer" }}>
                  <input
                    type="checkbox"
                    checked={displayOptions.showMinimap}
                    onChange={(e) => onChangeDisplayOptions({ showMinimap: e.target.checked })}
                  />
                  <span>{t("optMinimap")}</span>
                </label>
              </div>
            )}
          </div>

          {/* Navigation & Zoom Buttons */}
          <button className="btn" style={{ height: 24, fontSize: 11, padding: "0 7px" }} onClick={() => adapterRef.current?.focusInput()} title={t("navInput")}>
            <ArrowDownToLine size={12} /> {t("navInput")}
          </button>
          <button className="btn" style={{ height: 24, fontSize: 11, padding: "0 7px" }} onClick={() => adapterRef.current?.focusOutput()} title={t("navOutput")}>
            <ArrowUpFromLine size={12} /> {t("navOutput")}
          </button>
          <button
            className="btn"
            style={{ height: 24, fontSize: 11, padding: "0 7px" }}
            disabled={!selectedNodeId}
            onClick={() => adapterRef.current?.focusSelected(selectedNodeId)}
            title={t("navSelected")}
          >
            <Crosshair size={12} /> {t("navSelected")}
          </button>
          <button className="btn mono" style={{ height: 24, fontSize: 11, padding: "0 7px" }} onClick={() => adapterRef.current?.resetView()}>
            {t("navResetZoom")}
          </button>
          <button className="btn" style={{ height: 24, fontSize: 11, padding: "0 7px" }} onClick={() => adapterRef.current?.fitView()}>
            {t("navFitAll")}
          </button>
          <button
            className="btn btn-icon"
            style={{ height: 24, width: 24 }}
            onClick={() => setGraphFullscreen((v) => !v)}
            title={graphFullscreen ? t("navExitFullscreen") : t("navFullscreen")}
          >
            {graphFullscreen ? <Minimize2 size={12} /> : <Maximize2 size={12} />}
          </button>
        </div>
      </div>

      {/* Tensor Edge Inspector Card (when user clicks a connection in Netron) */}
      {selectedTensor && (
        <div
          data-testid="tensor-detail-card"
          className="card"
          style={{
            position: "absolute",
            top: 56,
            right: 14,
            width: 310,
            zIndex: 18,
            padding: 10,
            boxShadow: "var(--shadow-md)",
            display: "flex",
            flexDirection: "column",
            gap: 6,
          }}
        >
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
            <strong style={{ fontSize: 12 }}>{t("tensorDetailTitle")}</strong>
            <button className="btn btn-icon" style={{ height: 20, width: 20 }} onClick={onClearSelectedTensor}>
              <X size={12} />
            </button>
          </div>
          <div className="mono" style={{ fontSize: 11.5, fontWeight: 700, wordBreak: "break-all" }}>
            {selectedTensor.name}
          </div>
          <div className="mono" style={{ fontSize: 11, color: "var(--text-secondary)" }}>
            Shape: [{selectedTensor.shape.join(", ")}] · {selectedTensor.dtype}
          </div>
          <div className="mono" style={{ fontSize: 11, color: "var(--text-secondary)", display: "flex", gap: 10 }}>
            <span>{t("tensorElements", { count: selectedTensor.element_count !== null ? selectedTensor.element_count.toLocaleString() : "Unknown" })}</span>
            <span>{t("tensorMemory", { mem: formatBytes(selectedTensor.memory_bytes) })}</span>
          </div>
          {selectedTensor.producer_display && (
            <div style={{ fontSize: 11 }}>
              <span style={{ color: "var(--text-muted)" }}>{t("tensorProducer")}</span>
              {selectedTensor.producer_node_id ? (
                <button
                  className="btn"
                  style={{ height: 20, fontSize: 10.5, padding: "0 6px" }}
                  onClick={() => onSelectNode(selectedTensor.producer_node_id!, false)}
                >
                  {selectedTensor.producer_display}
                </button>
              ) : (
                <span className="mono">{selectedTensor.producer_display}</span>
              )}
            </div>
          )}
          {selectedTensor.consumer_node_ids.length > 0 && (
            <div style={{ fontSize: 11 }}>
              <div style={{ color: "var(--text-muted)", marginBottom: 3 }}>
                {t("tensorConsumers", { count: selectedTensor.consumer_node_ids.length })}
              </div>
              <div style={{ display: "flex", flexWrap: "wrap", gap: 4 }}>
                {selectedTensor.consumer_node_ids.slice(0, 6).map((cid, i) => (
                  <button
                    key={cid}
                    className="btn"
                    style={{ height: 20, fontSize: 10.5, padding: "0 6px" }}
                    onClick={() => onSelectNode(cid, false)}
                  >
                    {selectedTensor.consumer_displays[i] || cid}
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {/* Bottom-left Graph Node Counter & Netron Timing Badge */}
      {graph && (
        <div
          data-testid="graph-node-counter"
          className="card"
          style={{
            position: "absolute",
            bottom: 12,
            left: 12,
            zIndex: 15,
            padding: "5px 10px",
            fontSize: 11.5,
            display: "flex",
            alignItems: "center",
            gap: 8,
            flexWrap: "wrap",
            boxShadow: "var(--shadow-sm)",
          }}
        >
          <span className="badge badge-demo">
            {graph.view_mode === "neighborhood"
              ? t("neighborhoodBadge", { hops: graph.hops })
              : t("fullGraphBadge")}
          </span>
          <span className="mono" style={{ fontWeight: 600 }}>
            {t("nodeCountDisplay", {
              shown: graph.displayed_op_nodes ?? graph.rendered_nodes,
              total: graph.total_nodes,
            })}
          </span>
          {hideConstants && graph.constant_nodes > 0 && (
            <span style={{ color: "var(--text-muted)", fontSize: 11 }}>
              · {t("hiddenConstantsNote", { count: graph.constant_nodes })}
            </span>
          )}
          {loadMetrics && (
            <span className="mono" style={{ color: "var(--text-muted)", fontSize: 10.5 }}>
              · {t("netronMetricsLabel", { ms: loadMetrics.metrics.parseLayoutRenderMs })}
            </span>
          )}
        </div>
      )}

      {/* Embedded Offline Netron v9.4.0 SVG Graph Viewer */}
      <iframe
        ref={iframeRef}
        data-testid="netron-viewer-iframe"
        src="/netron/oxlab/viewer.html"
        title="Netron Graph Viewer"
        onLoad={() => {
          if (iframeRef.current && adapterRef.current) {
            adapterRef.current.attachIframe(iframeRef.current);
          }
        }}
        style={{
          width: "100%",
          height: "100%",
          border: "none",
          display: "block",
          background: "transparent",
        }}
      />
    </div>
  );
};
