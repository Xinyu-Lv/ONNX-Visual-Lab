import React from "react";
import type { AnimationStep, SimulationResult, TensorData } from "../types/onnx";
import { TensorGrid } from "./TensorGrid";
import { useI18n } from "../i18n";

interface SpecialViewsProps {
  sim: SimulationResult;
  step: AnimationStep | undefined;
  writtenMaps: Record<string, Map<string, number | boolean>>;
  lockedKey: string | null;
  relatedKeys: Set<string>;
  writingKeys?: Set<string>;
  writeEpoch?: string;
  onCellClick: (tid: string, coords: number[], lin: number, val: number | boolean | null) => void;
}

export const OperatorSpecialViews: React.FC<SpecialViewsProps> = ({
  sim,
  step,
  writtenMaps,
  lockedKey,
  relatedKeys,
  writingKeys,
  writeEpoch,
  onCellClick,
}) => {
  const { t } = useI18n();
  const op = sim.op_type;

  // 1. Intermediate Tensors (Reshape 1D, Softmax ShiftedExp, Attention Scores/Weights, Norm Normalized)
  const renderIntermediates = () => {
    const inters = (sim.extra?.intermediate_tensors as TensorData[] | undefined) || [];
    if (inters.length === 0) return null;
    return (
      <>
        {inters.map((it) => (
          <TensorGrid
            key={it.name}
            tensor={it}
            tensorId={it.name}
            titlePrefix={it.description_zh ? `${it.description_zh}:` : t("roleIntermediate") + ":"}
            writtenMap={writtenMaps[it.name]}
            highlights={step?.highlights}
            lockedKey={lockedKey}
            relatedKeys={relatedKeys}
            writingKeys={writingKeys}
            writeEpoch={writeEpoch}
            forceLinear={op === "Reshape" && it.name === "linear"}
            onCellClick={onCellClick}
          />
        ))}
      </>
    );
  };

  // 2. Transfer Arrows Summary
  const renderTransfers = () => {
    if (!step || !step.transfers || step.transfers.length === 0) return null;
    return (
      <div className="card-subtle" style={{ padding: "6px 8px" }}>
        <div style={{ fontSize: 11, fontWeight: 600, color: "var(--text-secondary)", marginBottom: 4 }}>
          {t("transferSummaryTitle")}
        </div>
        <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
          {step.transfers.slice(0, 8).map((t, i) => (
            <span
              key={i}
              className="mono anim-sync"
              style={{
                fontSize: 11,
                padding: "2px 6px",
                borderRadius: 4,
                background: "var(--bg-panel)",
                border: "1px solid var(--border-hairline)",
              }}
            >
              {t.label} {t.from_tensor}[{t.from_coords.join(",")}] → {t.to_tensor}[{t.to_coords.join(",")}] = {String(t.value)}
            </span>
          ))}
        </div>
      </div>
    );
  };

  // 3. Transpose vs Reshape side-by-side comparison
  const renderTransposeComparison = () => {
    if (op !== "Transpose") return null;
    const cmp = sim.extra?.reshape_comparison as TensorData | undefined;
    const diffList = (sim.extra?.reshape_diff_coords as number[][] | undefined) || [];
    if (!cmp) return null;
    const diffSet = new Set(diffList.map((c) => c.join(",")));
    return (
      <TensorGrid
        tensor={cmp}
        tensorId="reshape_cmp"
        titlePrefix={t("reshapeCmpTitle")}
        diffCoordKeys={diffSet}
        onCellClick={onCellClick}
      />
    );
  };

  // 4. Data-driven SVG curve (Exp + all activations/math/window functions with curve_samples)
  const renderCurve = () => {
    const samples = (sim.extra?.curve_samples as { x: number; y: number }[] | undefined) || [];
    if (samples.length < 2) return null;
    const title = String(sim.extra?.curve_title || `${sim.op_type}`);
    const xs = samples.map((s) => s.x);
    const ys = samples.map((s) => s.y);
    const minX = Math.min(...xs);
    const maxX = Math.max(...xs);
    const minY = Math.min(0, ...ys);
    const maxY = Math.max(0.5, ...ys);
    const W = 380;
    const H = 140;
    const pad = 24;
    const mapX = (x: number) => pad + ((x - minX) / Math.max(maxX - minX, 1e-6)) * (W - 2 * pad);
    const mapY = (y: number) => H - pad - ((y - minY) / Math.max(maxY - minY, 1e-6)) * (H - 2 * pad);
    const pathD = samples.map((s, idx) => `${idx === 0 ? "M" : "L"}${mapX(s.x).toFixed(1)},${mapY(s.y).toFixed(1)}`).join(" ");
    const pt = (step?.extra?.point as { x: number; y: number } | undefined) || null;

    return (
      <div className="card-subtle">
        <div style={{ fontSize: 11, fontWeight: 600, marginBottom: 4 }}>{title}</div>
        <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", maxHeight: 150, background: "var(--bg-panel)", borderRadius: 4, border: "1px solid var(--border-hairline)" }}>
          <line x1={pad} y1={mapY(0)} x2={W - pad} y2={mapY(0)} stroke="var(--border-strong)" strokeWidth="1" />
          {minX < 0 && maxX > 0 && (
            <line x1={mapX(0)} y1={pad / 2} x2={mapX(0)} y2={H - pad} stroke="var(--border-hairline)" strokeDasharray="3 3" />
          )}
          <path d={pathD} fill="none" stroke="var(--accent)" strokeWidth="2" />
          {pt && (
            <>
              <line className="anim-sync" x1={mapX(pt.x)} y1={mapY(0)} x2={mapX(pt.x)} y2={mapY(pt.y)} stroke="var(--warn)" strokeDasharray="3 2" />
              <circle className="anim-sync" cx={mapX(pt.x)} cy={mapY(pt.y)} r="5" fill="var(--warn)" stroke="#fff" strokeWidth="1.5" />
              <text x={Math.min(mapX(pt.x) + 8, W - 115)} y={Math.max(mapY(pt.y) - 6, 16)} fontSize="11" fill="var(--text-primary)" className="mono">
                ({pt.x}, {pt.y})
              </text>
            </>
          )}
          <text x={pad} y={H - 5} fontSize="10" fill="var(--text-muted)" className="mono">{minX.toFixed(1)}</text>
          <text x={W - pad - 24} y={H - 5} fontSize="10" fill="var(--text-muted)" className="mono">{maxX.toFixed(1)}</text>
          <text x={4} y={pad} fontSize="10" fill="var(--text-muted)" className="mono">{maxY.toFixed(1)}</text>
        </svg>
      </div>
    );
  };

  // 5. Data-driven Bar Chart (Softmax / LogSoftmax / Hardmax / Attention)
  const renderBarChart = () => {
    const bars = (step?.extra?.bar_chart as { label: string; value: number; highlight?: boolean }[] | undefined) || [];
    if (bars.length === 0) return null;
    const title = String(step?.extra?.bar_title || "");
    const maxAbs = Math.max(0.1, ...bars.map((b) => Math.abs(b.value)));
    return (
      <div className="card-subtle">
        <div style={{ fontSize: 11, fontWeight: 600, marginBottom: 6 }}>{title}</div>
        <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
          {bars.map((b, i) => {
            const pct = Math.min(100, Math.round((Math.abs(b.value) / maxAbs) * 100));
            return (
              <div key={i} style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 11 }} className="mono">
                <span style={{ width: 58, color: "var(--text-secondary)" }}>{b.label}</span>
                <div style={{ flex: 1, height: 12, background: "var(--bg-panel)", borderRadius: 3, overflow: "hidden", border: "1px solid var(--border-hairline)" }}>
                  <div
                    style={{
                      width: `${pct}%`,
                      height: "100%",
                      background: b.highlight ? "var(--warn)" : b.value < 0 ? "var(--danger)" : "var(--accent)",
                      transition: "width var(--anim-duration, 320ms) ease",
                    }}
                  />
                </div>
                <span style={{ width: 56, textAlign: "right" }}>{b.value.toFixed(4)}</span>
              </div>
            );
          })}
        </div>
      </div>
    );
  };

  // 6. Normalization stats card
  const renderNormStats = () => {
    const stats = (step?.extra?.norm_stats as Record<string, unknown>[] | undefined) || [];
    if (stats.length === 0) return null;
    return (
      <div className="card-subtle">
        <div style={{ fontSize: 11, fontWeight: 600, marginBottom: 4 }}>{t("normStatsTitle")}</div>
        <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
          {stats.map((st, idx) => (
            <div key={idx} className="mono" style={{ fontSize: 11, padding: "4px 7px", borderRadius: 4, background: "var(--bg-panel)", border: "1px solid var(--border-hairline)" }}>
              {Object.entries(st).map(([k, v]) => `${k}=${String(v)}`).join(" · ")}
            </div>
          ))}
        </div>
      </div>
    );
  };

  // 7. Recurrent Gate values card (RNN / LSTM / GRU)
  const renderGateValues = () => {
    const gates = (step?.extra?.gate_values as { name: string; values: number[] }[] | undefined) || [];
    if (gates.length === 0) return null;
    return (
      <div className="card-subtle">
        <div style={{ fontSize: 11, fontWeight: 600, marginBottom: 4 }}>{t("recurrentGatesTitle")}</div>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(170px, 1fr))", gap: 6 }}>
          {gates.map((g, i) => (
            <div key={i} className="mono" style={{ fontSize: 11, padding: "4px 7px", borderRadius: 4, background: "var(--bg-panel)", border: "1px solid var(--border-hairline)" }}>
              <div style={{ color: "var(--text-muted)", fontSize: 10.5 }}>{g.name}</div>
              <div style={{ fontWeight: 700 }}>[{g.values.join(", ")}]</div>
            </div>
          ))}
        </div>
      </div>
    );
  };

  // 8. Sampling info card
  const renderSamplingInfo = () => {
    const info = step?.extra?.sampling_info as { sy: number; sx: number; neighbors: number } | undefined;
    if (!info) return null;
    return (
      <div className="card-subtle mono" style={{ fontSize: 11.5 }}>
        {t("samplingInfoLine", { sy: info.sy, sx: info.sx, neighbors: info.neighbors })}
      </div>
    );
  };

  // 9. Clip interval number line
  const renderClipLine = () => {
    if (op !== "Clip") return null;
    const bounds = sim.extra?.bounds as { min: number | null; max: number | null } | undefined;
    const mn = bounds?.min ?? -4;
    const mx = bounds?.max ?? 5;
    const xVal = (step?.extra?.x as number | undefined) ?? null;
    const yVal = (step?.extra?.y as number | undefined) ?? null;
    const status = (step?.extra?.interval_status as string | undefined) ?? "";

    const loView = Math.min(mn - 3, xVal !== null ? xVal - 1 : mn - 3);
    const hiView = Math.max(mx + 3, xVal !== null ? xVal + 1 : mx + 3);
    const W = 380;
    const H = 82;
    const pad = 26;
    const mapX = (v: number) => pad + ((v - loView) / Math.max(hiView - loView, 1e-6)) * (W - 2 * pad);

    return (
      <div className="card-subtle">
        <div style={{ fontSize: 11, fontWeight: 600, marginBottom: 4 }}>
          {t("clipLineTitle", { min: bounds?.min ?? "-∞", max: bounds?.max ?? "+∞" })}
        </div>
        <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", maxHeight: 90, background: "var(--bg-panel)", borderRadius: 4, border: "1px solid var(--border-hairline)" }}>
          <line x1={pad} y1={42} x2={W - pad} y2={42} stroke="var(--border-strong)" strokeWidth="2" />
          <line x1={mapX(mn)} y1={42} x2={mapX(mx)} y2={42} stroke="var(--role-output-border)" strokeWidth="5" />
          <line x1={mapX(mn)} y1={28} x2={mapX(mn)} y2={56} stroke="var(--role-output-border)" strokeWidth="2" />
          <line x1={mapX(mx)} y1={28} x2={mapX(mx)} y2={56} stroke="var(--role-output-border)" strokeWidth="2" />
          <text x={mapX(mn) - 10} y={70} fontSize="10" fill="var(--text-secondary)" className="mono">min={mn}</text>
          <text x={mapX(mx) - 10} y={70} fontSize="10" fill="var(--text-secondary)" className="mono">max={mx}</text>
          {xVal !== null && yVal !== null && (
            <>
              <circle className="anim-sync" cx={mapX(xVal)} cy={26} r="4.5" fill="var(--role-input-border)" />
              <text x={mapX(xVal) - 10} y={16} fontSize="10" fill="var(--role-input-text)" className="mono">x={xVal}</text>
              <circle className="anim-sync" cx={mapX(yVal)} cy={42} r="5" fill={status === "in_range" ? "var(--role-output-border)" : "var(--warn)"} stroke="#fff" strokeWidth="1.5" />
            </>
          )}
        </svg>
      </div>
    );
  };

  // 10. Byte / Dtype summary card (Cast / CastLike / Quantize*)
  const renderByteSummary = () => {
    const bs = sim.extra?.byte_summary as {
      from_dtype: string;
      to_dtype: string;
      elem_bytes_before: number;
      elem_bytes_after: number;
      total_bytes_before: number;
      total_bytes_after: number;
    } | undefined;
    if (!bs) return null;
    const ex = step?.extra as { from_val?: unknown; to_val?: unknown; rounding_error?: number | null } | undefined;
    return (
      <div className="card-subtle" style={{ display: "flex", flexWrap: "wrap", gap: 10, justifyContent: "space-between", fontSize: 11.5 }}>
        <div>
          <strong>{t("byteChangeTitle")}</strong>
          <span className="mono">{bs.from_dtype} ({t("bytePerElem", { b: bs.elem_bytes_before, total: bs.total_bytes_before })})</span>
          {" → "}
          <span className="mono">{bs.to_dtype} ({t("bytePerElem", { b: bs.elem_bytes_after, total: bs.total_bytes_after })})</span>
        </div>
        {ex && ex.from_val !== undefined && (
          <div className="mono">
            {t("curElemPrefix")}{String(ex.from_val)} → {String(ex.to_val)}
            {ex.rounding_error !== null && ex.rounding_error !== undefined ? ` (${t("errorWord")} ${ex.rounding_error})` : ""}
          </div>
        )}
      </div>
    );
  };

  return (
    <>
      {renderIntermediates()}
      {renderTransfers()}
      {renderTransposeComparison()}
      {renderCurve()}
      {renderBarChart()}
      {renderNormStats()}
      {renderGateValues()}
      {renderSamplingInfo()}
      {renderClipLine()}
      {renderByteSummary()}
    </>
  );
};
