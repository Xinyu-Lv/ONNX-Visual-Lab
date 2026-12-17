import React from "react";
import type { CatalogOperator, SimulationResult } from "../types/onnx";
import { MathFormula } from "./MathFormula";
import { useI18n } from "../i18n";

interface LearningFlowCanvasProps {
  simulation: SimulationResult | null;
  docOperator: CatalogOperator | null;
  zoom: number;
  currentStepIdx: number;
}

export const LearningFlowCanvas: React.FC<LearningFlowCanvasProps> = ({
  simulation,
  docOperator,
  zoom,
  currentStepIdx,
}) => {
  const { t } = useI18n();

  const roleLabel = (role: string) => {
    const map: Record<string, string> = {
      input: t("roleInput"),
      weight: t("roleWeight"),
      bias: t("roleBias"),
      intermediate: t("roleIntermediate"),
      output: t("roleOutput"),
    };
    return map[role] || role;
  };

  if (!simulation && !docOperator) {
    return (
      <div className="center-pane canvas-grid-bg" style={{ alignItems: "center", justifyContent: "center" }}>
        <div style={{ color: "var(--text-muted)" }}>{t("loadingOp")}</div>
      </div>
    );
  }

  if (!simulation && docOperator) {
    return (
      <div className="center-pane canvas-grid-bg" style={{ alignItems: "center", justifyContent: "center", overflow: "auto", padding: 24 }}>
        <div style={{ transform: `scale(${zoom})`, transformOrigin: "center center", display: "flex", flexDirection: "column", alignItems: "center", gap: 18 }}>
          <div style={{ display: "flex", gap: 12, flexWrap: "wrap", justifyContent: "center" }}>
            {docOperator.inputs.map((inp) => (
              <div key={inp.name} className="card" style={{ minWidth: 145, borderLeft: "3px solid var(--role-input-border)" }}>
                <div style={{ fontSize: 11, color: "var(--role-input-text)", fontWeight: 700 }}>
                  {t("roleInput")} {inp.optional ? t("optionalTag") : ""}
                </div>
                <div className="mono" style={{ fontWeight: 600 }}>{inp.name}</div>
                <div className="mono" style={{ fontSize: 10.5, color: "var(--text-muted)" }}>
                  {inp.types.slice(0, 3).join(", ")}
                </div>
              </div>
            ))}
          </div>

          <svg width="24" height="28" viewBox="0 0 24 28">
            <line x1="12" y1="0" x2="12" y2="22" stroke="var(--border-strong)" strokeWidth="1.5" />
            <polygon points="7,20 17,20 12,27" fill="var(--border-strong)" />
          </svg>

          <div className="card" style={{ minWidth: 280, textAlign: "center", border: "1.5px solid var(--border-strong)" }}>
            <div style={{ display: "flex", justifyContent: "center", alignItems: "center", gap: 8 }}>
              <span className="mono" style={{ fontSize: 16, fontWeight: 800 }}>{docOperator.op_type}</span>
              <span className="badge badge-doc">{t("statusDocOnly")}</span>
            </div>
            {docOperator.zh_name !== docOperator.op_type && (
              <div style={{ fontSize: 13, fontWeight: 600, marginTop: 4 }}>{docOperator.zh_name}</div>
            )}
            <div style={{ fontSize: 11.5, color: "var(--text-secondary)", marginTop: 6 }}>{docOperator.summary_zh}</div>
          </div>

          <svg width="24" height="28" viewBox="0 0 24 28">
            <line x1="12" y1="0" x2="12" y2="22" stroke="var(--border-strong)" strokeWidth="1.5" />
            <polygon points="7,20 17,20 12,27" fill="var(--border-strong)" />
          </svg>

          <div style={{ display: "flex", gap: 12, flexWrap: "wrap", justifyContent: "center" }}>
            {docOperator.outputs.map((out) => (
              <div key={out.name} className="card" style={{ minWidth: 145, borderLeft: "3px solid var(--role-output-border)" }}>
                <div style={{ fontSize: 11, color: "var(--role-output-text)", fontWeight: 700 }}>{t("roleOutput")}</div>
                <div className="mono" style={{ fontWeight: 600 }}>{out.name}</div>
              </div>
            ))}
          </div>
        </div>
      </div>
    );
  }

  const sim = simulation!;
  const step = sim.steps[currentStepIdx];
  const attrEntries = Object.entries(sim.attrs || {});

  return (
    <div className="center-pane canvas-grid-bg" style={{ overflow: "auto", padding: 24, alignItems: "center", justifyContent: "center" }}>
      <div
        style={{
          transform: `scale(${zoom})`,
          transformOrigin: "center center",
          transition: "transform 0.12s ease",
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          gap: 14,
          maxWidth: 680,
          width: "100%",
        }}
      >
        <div style={{ display: "flex", gap: 12, flexWrap: "wrap", justifyContent: "center" }}>
          {sim.inputs.map((inp) => (
            <div key={inp.name} className={`tensor-block role-${inp.role}`} style={{ minWidth: 165, background: "var(--bg-panel)", boxShadow: "var(--shadow-sm)" }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                <span className="mono" style={{ fontWeight: 700, fontSize: 12.5 }}>{inp.name}</span>
                <span className="badge badge-doc">{roleLabel(inp.role)}</span>
              </div>
              <div className="mono" style={{ fontSize: 11.5, color: "var(--text-secondary)", marginTop: 4 }}>
                Shape: [{inp.shape.join(", ")}]
              </div>
              <div className="mono" style={{ fontSize: 11, color: "var(--text-muted)" }}>
                {inp.dtype} · {t("elementsCount", { count: inp.size })}
              </div>
            </div>
          ))}
        </div>

        <svg width="24" height="30" viewBox="0 0 24 30">
          <line x1="12" y1="0" x2="12" y2="23" stroke="var(--accent)" strokeWidth="1.5" />
          <polygon points="7,21 17,21 12,29" fill="var(--accent)" />
        </svg>

        <div
          className="card"
          style={{
            minWidth: 320,
            maxWidth: 520,
            border: "1.5px solid var(--accent-border)",
            boxShadow: "var(--shadow-md)",
            textAlign: "center",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", justifyContent: "center", gap: 8 }}>
            <span className="mono" style={{ fontSize: 16, fontWeight: 800, color: "var(--accent)" }}>
              {sim.metadata.op_type}
            </span>
            {sim.metadata.zh_name !== sim.metadata.op_type && (
              <span style={{ fontSize: 13.5, fontWeight: 700 }}>{sim.metadata.zh_name}</span>
            )}
            <span className="badge badge-demo">Opset {sim.opset}</span>
          </div>

          {attrEntries.length > 0 && (
            <div style={{ display: "flex", flexWrap: "wrap", justifyContent: "center", gap: 6, marginTop: 8 }}>
              {attrEntries.map(([k, v]) => (
                <span
                  key={k}
                  className="mono"
                  style={{
                    fontSize: 11,
                    padding: "2px 7px",
                    borderRadius: 4,
                    background: "var(--bg-subtle)",
                    border: "1px solid var(--border-hairline)",
                  }}
                >
                  {k}={Array.isArray(v) ? `[${v.join(",")}]` : String(v)}
                </span>
              ))}
            </div>
          )}

          {sim.valid && sim.explain?.formulas_latex?.[0] && (
            <div style={{ marginTop: 10, padding: "6px 8px", borderRadius: 5, background: "var(--bg-subtle)", overflowX: "auto" }}>
              <MathFormula latex={sim.explain.formulas_latex[0]} />
            </div>
          )}

          {!sim.valid && (
            <div className="error-banner" style={{ marginTop: 8, textAlign: "left" }}>
              {t("invalidInputBanner")}
            </div>
          )}
        </div>

        <svg width="24" height="30" viewBox="0 0 24 30">
          <line x1="12" y1="0" x2="12" y2="23" stroke="var(--role-output-border)" strokeWidth="1.5" />
          <polygon points="7,21 17,21 12,29" fill="var(--role-output-border)" />
        </svg>

        <div style={{ display: "flex", gap: 12, flexWrap: "wrap", justifyContent: "center" }}>
          {sim.outputs.length > 0 ? (
            sim.outputs.map((out) => (
              <div key={out.name} className="tensor-block role-output" style={{ minWidth: 180, background: "var(--bg-panel)", boxShadow: "var(--shadow-sm)" }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                  <span className="mono" style={{ fontWeight: 700, fontSize: 12.5 }}>{out.name}</span>
                  <span className="badge badge-demo">{t("roleOutput")}</span>
                </div>
                <div className="mono" style={{ fontSize: 11.5, color: "var(--text-secondary)", marginTop: 4 }}>
                  Shape: [{out.shape.join(", ")}]
                </div>
                <div className="mono" style={{ fontSize: 11, color: "var(--text-muted)" }}>
                  {out.dtype} · {t("elementsCount", { count: out.size })}
                </div>
              </div>
            ))
          ) : (
            <div className="tensor-block role-output" style={{ minWidth: 180, color: "var(--text-muted)" }}>
              {t("outputUnavailable")}
            </div>
          )}
        </div>

        {sim.valid && step && (
          <div className="info-banner" style={{ maxWidth: 520, width: "100%", textAlign: "center" }}>
            <strong>{t("currentAnimStep", { cur: currentStepIdx + 1, total: sim.steps.length })}</strong>
            {step.title_zh}
          </div>
        )}
      </div>
    </div>
  );
};
