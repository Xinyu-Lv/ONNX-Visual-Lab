import React, { useMemo, useState } from "react";
import { PanelRightClose, PanelRightOpen, Maximize2, Minimize2, RotateCcw, ExternalLink } from "lucide-react";
import type {
  CatalogOperator,
  ModelSummary,
  NodeDetailDTO,
  SimulationResult,
  TeachingAdaptationDTO,
  TensorData,
} from "../types/onnx";
import { MathFormula } from "./MathFormula";
import { TensorGrid } from "./TensorGrid";
import { OperatorSpecialViews } from "./OperatorSpecialViews";
import { PlaybackControls } from "./PlaybackControls";
import { ParameterEditor } from "./ParameterEditor";
import { ExplainTabs } from "./ExplainTabs";
import { RealNodeView } from "./RealNodeView";
import { useI18n } from "../i18n";

interface OperatorLabPanelProps {
  mode: "learn" | "model";
  width: number;
  collapsed: boolean;
  fullscreen: boolean;
  onToggleCollapse: () => void;
  onToggleFullscreen: () => void;
  simulation: SimulationResult | null;
  docOperator: CatalogOperator | null;
  nodeDetail: NodeDetailDTO | null;
  teachingAdaptation: TeachingAdaptationDTO | null;
  modelSummary: ModelSummary | null;
  currentStep: number;
  playing: boolean;
  speed: number;
  loopEnabled: boolean;
  loopTick: number;
  onTogglePlay: () => void;
  onToggleLoop: () => void;
  onPrev: () => void;
  onNext: () => void;
  onScrub: (idx: number) => void;
  onReplay: () => void;
  onChangeSpeed: (s: number) => void;
  onSimulate: (payload: {
    op_type: string;
    preset_id?: string | null;
    opset?: number;
    attrs: Record<string, unknown>;
    inputs: TensorData[];
  }) => void;
  onSelectPreset: (presetId: string) => void;
  onResetDefault: () => void;
  onResetNodeTeaching: () => void;
  onInferShapes: (overrides: Record<string, number[]>) => void;
  onJumpToNode: (nodeId: string) => void;
}

export const OperatorLabPanel: React.FC<OperatorLabPanelProps> = ({
  mode,
  width,
  collapsed,
  fullscreen,
  onToggleCollapse,
  onToggleFullscreen,
  simulation,
  docOperator,
  nodeDetail,
  teachingAdaptation,
  modelSummary,
  currentStep,
  playing,
  speed,
  loopEnabled,
  loopTick,
  onTogglePlay,
  onToggleLoop,
  onPrev,
  onNext,
  onScrub,
  onReplay,
  onChangeSpeed,
  onSimulate,
  onSelectPreset,
  onResetDefault,
  onResetNodeTeaching,
  onInferShapes,
  onJumpToNode,
}) => {
  const { t, lang } = useI18n();
  const [modelViewTab, setModelViewTab] = useState<"teach" | "real" | "theory">("teach");
  const [lockedKey, setLockedKey] = useState<string | null>(null);

  const step = simulation?.valid ? simulation.steps[currentStep] : undefined;

  // Derive cumulative written state for all output/intermediate tensors strictly from steps[0..currentStep]
  const writtenMaps = useMemo(() => {
    const maps: Record<string, Map<string, number | boolean>> = {};
    if (!simulation || !simulation.valid || simulation.steps.length === 0) return maps;
    // Initialize maps for outputs and intermediate buffers
    for (const out of simulation.outputs) {
      maps[out.name] = new Map();
    }
    const inters = (simulation.extra?.intermediate_tensors as TensorData[] | undefined) || [];
    for (const it of inters) {
      maps[it.name] = new Map();
    }

    const upto = Math.min(currentStep, simulation.steps.length - 1);
    for (let s = 0; s <= upto; s++) {
      const st = simulation.steps[s];
      for (const w of st.writes) {
        if (!maps[w.tensor_id]) maps[w.tensor_id] = new Map();
        const ck = w.coords.join(",");
        if (w.mode === "accumulate") {
          const prev = Number(maps[w.tensor_id].get(ck) ?? 0);
          const delta = Number(w.delta ?? 0);
          maps[w.tensor_id].set(ck, Number((prev + delta).toFixed(6)));
        } else {
          maps[w.tensor_id].set(ck, w.value);
        }
      }
    }
    return maps;
  }, [simulation, currentStep]);

  const lockedTrace = useMemo(() => {
    if (!lockedKey || !simulation?.trace_map?.entries) return null;
    return simulation.trace_map.entries[lockedKey] ?? null;
  }, [lockedKey, simulation]);

  const relatedKeys = useMemo(() => {
    const set = new Set<string>();
    if (!lockedTrace) return set;
    for (const s of lockedTrace.sources) {
      set.add(`${s.tensor_id}:${s.coords.join(",")}`);
    }
    for (const t of lockedTrace.targets) {
      set.add(`${t.tensor_id}:${t.coords.join(",")}`);
    }
    return set;
  }, [lockedTrace]);

  const writingKeys = useMemo(() => {
    const set = new Set<string>();
    if (!step) return set;
    for (const w of step.writes) {
      set.add(`${w.tensor_id}:${w.coords.join(",")}`);
    }
    return set;
  }, [step]);

  const writeEpoch = `${currentStep}_${loopTick}`;

  const handleCellClick = (tid: string, coords: number[]) => {
    const key = `${tid}:${coords.join(",")}`;
    setLockedKey((prev) => (prev === key ? null : key));
  };

  if (collapsed && !fullscreen) {
    return (
      <div
        style={{
          width: 36,
          background: "var(--bg-panel)",
          borderLeft: "1px solid var(--border-hairline)",
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          paddingTop: 10,
          gap: 10,
        }}
      >
        <button className="btn btn-icon" onClick={onToggleCollapse} title={t("expandLab")}>
          <PanelRightOpen size={15} />
        </button>
        <span style={{ writingMode: "vertical-rl", fontSize: 12, color: "var(--text-secondary)", letterSpacing: 2 }}>
          {t("labTitle")}
        </span>
      </div>
    );
  }

  const titleOp = nodeDetail?.op_type || simulation?.metadata.op_type || docOperator?.op_type || t("labTitle");
  const titleZh =
    lang === "zh-CN"
      ? (nodeDetail?.zh_name || simulation?.metadata.zh_name || docOperator?.zh_name || "")
      : "";
  const supportStatus = nodeDetail?.support_status || simulation?.metadata.support_status || docOperator?.support_status || "demo";

  const showRealTab = mode === "model" && nodeDetail && (modelViewTab === "real" || (!simulation && modelViewTab === "teach"));
  const showTheoryTab = mode === "model" && nodeDetail && modelViewTab === "theory";

  return (
    <aside
      className={`right-lab ${fullscreen ? "fullscreen" : ""}`}
      style={fullscreen ? undefined : { width }}
    >
      {/* Header */}
      <div
        style={{
          padding: "9px 12px",
          borderBottom: "1px solid var(--border-hairline)",
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: 8,
          background: "var(--bg-panel)",
        }}
      >
        <div style={{ minWidth: 0 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
            <span className="mono" style={{ fontWeight: 800, fontSize: 14 }}>{titleOp}</span>
            {titleZh && <span style={{ fontWeight: 600, fontSize: 13 }}>{titleZh}</span>}
            <span
              className={`badge ${
                supportStatus === "demo"
                  ? "badge-demo"
                  : supportStatus === "custom"
                  ? "badge-custom"
                  : "badge-doc"
              }`}
            >
              {supportStatus === "demo" ? t("statusDemo") : supportStatus === "custom" ? t("statusCustom") : t("statusDocOnly")}
            </span>
          </div>
          {simulation?.metadata.view_hints?.weight_layout_label ? (
            <div className="mono" style={{ fontSize: 10.5, color: "var(--accent)", marginTop: 2 }}>
              {String(simulation.metadata.view_hints.weight_layout_label)}
            </div>
          ) : null}
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 4 }}>
          {mode === "model" && nodeDetail && (
            <div className="segmented" style={{ marginRight: 4 }}>
              <button
                data-testid="tab-real-node"
                className={showRealTab ? "active" : ""}
                onClick={() => setModelViewTab("real")}
              >
                {t("viewReal")}
              </button>
              <button
                data-testid="tab-teach-node"
                className={modelViewTab === "teach" && simulation ? "active" : ""}
                disabled={!simulation}
                onClick={() => setModelViewTab("teach")}
                title={simulation ? t("viewTeachingTip") : t("viewTeachingDisabled")}
              >
                {t("viewTeaching")}
              </button>
              <button
                data-testid="tab-theory-node"
                className={modelViewTab === "theory" ? "active" : ""}
                onClick={() => setModelViewTab("theory")}
              >
                {t("viewTheory")}
              </button>
            </div>
          )}
          <button
            className="btn btn-icon"
            onClick={onToggleFullscreen}
            title={fullscreen ? t("exitFullscreen") : t("enterFullscreen")}
          >
            {fullscreen ? <Minimize2 size={14} /> : <Maximize2 size={14} />}
          </button>
          {!fullscreen && (
            <button className="btn btn-icon" onClick={onToggleCollapse} title={t("collapseLab")}>
              <PanelRightClose size={14} />
            </button>
          )}
        </div>
      </div>

      {/* Scrollable Body */}
      <div className="lab-scroll">
        {/* In Model mode, show teaching substitution banner if applicable */}
        {mode === "model" && teachingAdaptation && (
          <div className={teachingAdaptation.can_preserve_semantics ? "info-banner" : "warn-banner"}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
              <strong>{teachingAdaptation.reason_zh}</strong>
              {teachingAdaptation.downscaled && simulation && (
                <button className="btn" style={{ height: 22, fontSize: 11 }} onClick={onResetNodeTeaching}>
                  <RotateCcw size={11} /> {t("resetNodeTeaching")}
                </button>
              )}
            </div>
            {teachingAdaptation.substitutions.length > 0 && (
              <ul style={{ margin: "6px 0 0 16px", padding: 0, fontSize: 11.5 }}>
                {teachingAdaptation.substitutions.map((s, i) => (
                  <li key={i}>
                    <strong>{s.item}：</strong>
                    <span className="mono">{s.original}</span> → <span className="mono">{s.adapted}</span>（{s.reason_zh}）
                  </li>
                ))}
              </ul>
            )}
          </div>
        )}

        {showRealTab && nodeDetail ? (
          <RealNodeView
            nodeDetail={nodeDetail}
            modelSummary={modelSummary}
            onInferShapes={onInferShapes}
            onJumpToNode={onJumpToNode}
          />
        ) : showTheoryTab ? (
          simulation?.explain ? (
            <ExplainTabs explain={simulation.explain} />
          ) : docOperator ? (
            <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              <div className="card">
                <div className="section-title">
                  <span>{t("opSpecTitle", { opset: docOperator.since_version })}</span>
                  {docOperator.onnx_doc_url && (
                    <a href={docOperator.onnx_doc_url} target="_blank" rel="noreferrer" style={{ fontSize: 11, color: "var(--accent)", display: "inline-flex", alignItems: "center", gap: 3 }}>
                      {t("officialDoc")} <ExternalLink size={11} />
                    </a>
                  )}
                </div>
                <div style={{ fontSize: 12 }}>{docOperator.summary_zh}</div>
                {docOperator.doc_summary && (
                  <pre className="code-block" style={{ marginTop: 8, whiteSpace: "pre-wrap" }}>{docOperator.doc_summary}</pre>
                )}
              </div>
            </div>
          ) : (
            <div className="card" style={{ color: "var(--text-muted)" }}>{t("emptyLabHint")}</div>
          )
        ) : simulation ? (
          <>
            {/* Unified Role Legend */}
            <div className="legend-bar">
              <span className="legend-chip"><span className="legend-swatch swatch-input" /> {t("roleInput")}</span>
              <span className="legend-chip"><span className="legend-swatch swatch-weight" /> {t("roleWeight")}</span>
              <span className="legend-chip"><span className="legend-swatch swatch-bias" /> {t("roleBias")}</span>
              <span className="legend-chip"><span className="legend-swatch swatch-inter" /> {t("roleIntermediate")}</span>
              <span className="legend-chip"><span className="legend-swatch swatch-output" /> {t("roleOutput")}（"·" {t("unwrittenHint")}）</span>
            </div>

            {/* Playback Controls */}
            <PlaybackControls
              totalSteps={simulation.steps.length}
              currentStep={currentStep}
              playing={playing}
              speed={speed}
              loopEnabled={loopEnabled}
              onTogglePlay={onTogglePlay}
              onToggleLoop={onToggleLoop}
              onPrev={onPrev}
              onNext={onNext}
              onScrub={onScrub}
              onReplay={onReplay}
              onChangeSpeed={onChangeSpeed}
            />

            {simulation.truncated && simulation.truncation_note_zh && (
              <div className="warn-banner">{simulation.truncation_note_zh}</div>
            )}

            {/* Current Step Inspector */}
            {simulation.valid && step && (
              <div className="card" style={{ borderColor: "var(--accent-border)" }}>
                <div style={{ fontWeight: 700, fontSize: 12.5, color: "var(--accent)" }}>
                  {step.title_zh}
                </div>
                <div style={{ fontSize: 12, color: "var(--text-secondary)", marginTop: 4 }}>
                  {step.description_zh}
                </div>
                {step.formula_latex && (
                  <div style={{ marginTop: 6, padding: "5px 8px", borderRadius: 4, background: "var(--bg-subtle)", overflowX: "auto" }}>
                    <MathFormula latex={step.formula_latex} />
                  </div>
                )}
              </div>
            )}

            {/* Animation Stage: Inputs + Special Views + Outputs */}
            <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              {simulation.inputs.map((inp) => (
                <TensorGrid
                  key={inp.name}
                  tensor={inp}
                  highlights={step?.highlights}
                  lockedKey={lockedKey}
                  relatedKeys={relatedKeys}
                  onCellClick={handleCellClick}
                />
              ))}

              {simulation.valid && (
                <OperatorSpecialViews
                  sim={simulation}
                  step={step}
                  writtenMaps={writtenMaps}
                  lockedKey={lockedKey}
                  relatedKeys={relatedKeys}
                  writingKeys={writingKeys}
                  writeEpoch={writeEpoch}
                  onCellClick={handleCellClick}
                />
              )}

              {simulation.valid &&
                simulation.outputs.map((out) => (
                  <TensorGrid
                    key={out.name}
                    tensor={out}
                    writtenMap={writtenMaps[out.name]}
                    highlights={step?.highlights}
                    lockedKey={lockedKey}
                    relatedKeys={relatedKeys}
                    writingKeys={writingKeys}
                    writeEpoch={writeEpoch}
                    onCellClick={handleCellClick}
                  />
                ))}
            </div>

            {/* Bidirectional Locked Trace Info */}
            {lockedKey && (
              <div className="info-banner">
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <strong>{t("lockedTraceTitle", { key: lockedKey })}</strong>
                  <button className="btn" style={{ height: 20, fontSize: 10.5 }} onClick={() => setLockedKey(null)}>
                    {t("unlockTrace")}
                  </button>
                </div>
                {lockedTrace ? (
                  <div style={{ marginTop: 4, fontSize: 11.5 }}>
                    <div className="mono">{lockedTrace.formula_zh}</div>
                    {lockedTrace.sources.length > 0 && (
                      <div style={{ marginTop: 3 }}>
                        {t("traceSources")}
                        {lockedTrace.sources.slice(0, 8).map((s, i) => (
                          <span key={i} className="mono" style={{ marginRight: 8 }}>
                            {s.tensor_id}[{s.coords.join(",")}]={String(s.value)} ({t("traceLinear", { idx: s.linear_index ?? "-" })})
                          </span>
                        ))}
                      </div>
                    )}
                    {lockedTrace.targets.length > 0 && (
                      <div style={{ marginTop: 3 }}>
                        {t("traceTargets")}
                        {lockedTrace.targets.slice(0, 8).map((tg, i) => (
                          <span key={i} className="mono" style={{ marginRight: 8 }}>
                            {tg.tensor_id}[{tg.coords.join(",")}]={String(tg.value)} ({t("traceLinear", { idx: tg.linear_index ?? "-" })})
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                ) : (
                  <div style={{ fontSize: 11, color: "var(--text-muted)", marginTop: 2 }}>
                    {t("traceEmptyHint")}
                  </div>
                )}
              </div>
            )}

            {/* Partial Calculation Table for Conv / ConvTranspose / MatMul */}
            {step && step.partial_calcs && step.partial_calcs.length > 0 && (
              <div className="card">
                <div className="section-title">{t("partialCalcTitle")}</div>
                <div style={{ maxHeight: 170, overflowY: "auto" }}>
                  <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 11 }} className="mono">
                    <thead>
                      <tr style={{ textAlign: "left", borderBottom: "1px solid var(--border-hairline)", color: "var(--text-muted)" }}>
                        <th style={{ padding: "3px 4px" }}>{t("colItem")}</th>
                        <th style={{ padding: "3px 4px" }}>{t("colInput")}</th>
                        <th style={{ padding: "3px 4px" }}>{t("colWeight")}</th>
                        <th style={{ padding: "3px 4px" }}>{t("colProduct")}</th>
                        <th style={{ padding: "3px 4px" }}>{t("colRunningSum")}</th>
                      </tr>
                    </thead>
                    <tbody>
                      {step.partial_calcs.map((pc, idx) => (
                        <tr
                          key={idx}
                          style={{
                            borderBottom: "1px dashed var(--border-hairline)",
                            color: pc.is_padding ? "var(--text-muted)" : "var(--text-primary)",
                          }}
                        >
                          <td style={{ padding: "3px 4px" }}>{pc.label}</td>
                          <td style={{ padding: "3px 4px" }}>{pc.is_padding ? "0 (pad)" : String(pc.input_val ?? "-")}</td>
                          <td style={{ padding: "3px 4px" }}>{String(pc.weight_val ?? "-")}</td>
                          <td style={{ padding: "3px 4px" }}>{String(pc.product ?? "-")}</td>
                          <td style={{ padding: "3px 4px", fontWeight: 600 }}>{String(pc.running_sum ?? "-")}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}

            {/* Interactive Parameter Editor */}
            <ParameterEditor
              sim={simulation}
              onSimulate={onSimulate}
              onSelectPreset={onSelectPreset}
              onResetDefault={onResetDefault}
            />

            {/* Explanation, Formulas, Code & Deployment Notes */}
            {simulation.explain && <ExplainTabs explain={simulation.explain} />}
          </>
        ) : docOperator ? (
          <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            <div className="info-banner">
              {t("docOnlyNotice")}
            </div>
            <div className="card">
              <div className="section-title">
                <span>{t("opSpecTitle", { opset: docOperator.since_version })}</span>
                {docOperator.onnx_doc_url && (
                  <a href={docOperator.onnx_doc_url} target="_blank" rel="noreferrer" style={{ fontSize: 11, color: "var(--accent)", display: "inline-flex", alignItems: "center", gap: 3 }}>
                    {t("officialDoc")} <ExternalLink size={11} />
                  </a>
                )}
              </div>
              <div style={{ fontSize: 12 }}>{docOperator.summary_zh}</div>
              {docOperator.doc_summary && (
                <pre className="code-block" style={{ marginTop: 8, whiteSpace: "pre-wrap" }}>{docOperator.doc_summary}</pre>
              )}
            </div>
            <div className="card">
              <div className="section-title">{t("schemaIO")}</div>
              {docOperator.inputs.map((i) => (
                <div key={i.name} className="mono" style={{ fontSize: 11.5, padding: "3px 0" }}>
                  IN <strong>{i.name}</strong> {i.optional ? t("optionalTag") : ""} · {i.types.slice(0, 4).join(", ")}
                </div>
              ))}
              {docOperator.outputs.map((o) => (
                <div key={o.name} className="mono" style={{ fontSize: 11.5, padding: "3px 0" }}>
                  OUT <strong>{o.name}</strong> · {o.types.slice(0, 4).join(", ")}
                </div>
              ))}
            </div>
            {docOperator.attributes.length > 0 && (
              <div className="card">
                <div className="section-title">{t("schemaAttrs")}</div>
                {docOperator.attributes.map((a) => (
                  <div key={a.name} className="mono" style={{ fontSize: 11.5, padding: "3px 0", borderBottom: "1px dashed var(--border-hairline)" }}>
                    <strong>{a.name}</strong> ({a.type}){a.default_value ? `${t("defaultPrefix")}${a.default_value}` : ""}
                  </div>
                ))}
              </div>
            )}
          </div>
        ) : (
          <div className="card" style={{ color: "var(--text-muted)" }}>
            {t("emptyLabHint")}
          </div>
        )}
      </div>
    </aside>
  );
};
