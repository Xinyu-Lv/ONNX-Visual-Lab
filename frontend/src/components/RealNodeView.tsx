import React, { useState } from "react";
import type { ModelSummary, NodeDetailDTO, ShapeSource } from "../types/onnx";
import { useI18n, type I18nKey } from "../i18n";

interface RealNodeViewProps {
  nodeDetail: NodeDetailDTO;
  modelSummary: ModelSummary | null;
  onInferShapes: (overrides: Record<string, number[]>) => void;
  onJumpToNode: (nodeId: string) => void;
}

const SOURCE_LABEL_KEYS: Record<ShapeSource, { key: I18nKey; cls: string }> = {
  file_declared: { key: "srcFileDeclared", cls: "badge-demo" },
  static_inferred: { key: "srcStaticInferred", cls: "badge-demo" },
  user_override: { key: "srcUserOverride", cls: "badge-custom" },
  runtime_measured: { key: "srcRuntimeMeasured", cls: "badge-demo" },
  unknown: { key: "srcUnknown", cls: "badge-doc" },
};

function formatBytes(bytes: number | null | undefined): string {
  if (bytes === null || bytes === undefined) return "-";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatCount(n: number | null | undefined): string {
  if (n === null || n === undefined) return "-";
  return n.toLocaleString();
}

export const RealNodeView: React.FC<RealNodeViewProps> = ({
  nodeDetail,
  modelSummary,
  onInferShapes,
  onJumpToNode,
}) => {
  const { t } = useI18n();
  const [overrideTexts, setOverrideTexts] = useState<Record<string, string>>(() => {
    const init: Record<string, string> = {};
    modelSummary?.inputs.forEach((inp) => {
      init[inp.name] = inp.shape.join(", ");
    });
    return init;
  });

  const handleRunInfer = () => {
    const parsed: Record<string, number[]> = {};
    Object.entries(overrideTexts).forEach(([k, v]) => {
      const nums = v
        .replace(/[\[\]]/g, "")
        .split(/[,x×\s]+/)
        .filter(Boolean)
        .map((x) => Number(x));
      if (nums.length > 0 && nums.every((n) => Number.isInteger(n) && n > 0)) {
        parsed[k] = nums;
      }
    });
    onInferShapes(parsed);
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
      {nodeDetail.warnings_zh.map((w, i) => (
        <div key={i} className="warn-banner">{w}</div>
      ))}

      <div className="card">
        <div className="section-title">{t("realNodeTitle")}</div>
        <div className="mono" style={{ fontSize: 11.5, display: "grid", gridTemplateColumns: "1fr 1fr", gap: 4 }}>
          <div>{t("nodeNameField", { name: nodeDetail.name || t("unnamedNode") })}</div>
          <div>{t("nodeIndexField", { index: nodeDetail.index })}</div>
          <div>{t("opTypeField", { op: nodeDetail.op_type })}</div>
          <div>{t("domainField", { domain: nodeDetail.domain || "ai.onnx", opset: nodeDetail.opset })}</div>
        </div>
      </div>

      {/* Parameter & Compute Metrics */}
      <div className="card" data-testid="real-node-metrics">
        <div className="section-title">{t("nodeMetricsTitle")}</div>
        <div className="mono" style={{ fontSize: 11.5, display: "grid", gridTemplateColumns: "1fr 1fr", gap: 4 }}>
          <div>{t("metricParams")}{formatCount(nodeDetail.param_count)}</div>
          <div>{t("metricWeightMem")}{formatBytes(nodeDetail.weight_memory_bytes)}</div>
          <div>{t("metricActMem")}{formatBytes(nodeDetail.activation_memory_bytes)}</div>
          <div>{t("metricMacs")}{formatCount(nodeDetail.estimated_macs)}</div>
          <div>{t("metricFlops")}{formatCount(nodeDetail.estimated_flops)}</div>
        </div>
      </div>

      {/* Inputs */}
      <div className="card">
        <div className="section-title">{t("inputTensors", { count: nodeDetail.inputs.length })}</div>
        <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
          {nodeDetail.inputs.map((inp, idx) => {
            const badge = SOURCE_LABEL_KEYS[inp.shape_source] || SOURCE_LABEL_KEYS.unknown;
            return (
              <div key={idx} className="card-subtle">
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
                  <span className="mono" style={{ fontWeight: 600, fontSize: 11.5, wordBreak: "break-all" }}>
                    [{idx}] {inp.name}
                  </span>
                  <span className={`badge ${badge.cls}`}>{t(badge.key)}</span>
                </div>
                {!inp.is_optional_missing && (
                  <div className="mono" style={{ fontSize: 11, color: "var(--text-secondary)", marginTop: 2 }}>
                    Shape: [{inp.shape.join(", ")}] · {inp.dtype} {inp.is_initializer ? `· ${t("constWeight")}` : ""}
                  </div>
                )}
                {inp.preview_values && inp.preview_values.length > 0 && (
                  <div className="mono" style={{ fontSize: 10.5, color: "var(--text-muted)", marginTop: 3 }}>
                    {t("valuePreview")} [{inp.preview_values.slice(0, 8).join(", ")}{inp.preview_values.length > 8 ? ", ..." : ""}]
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </div>

      {/* Outputs */}
      <div className="card">
        <div className="section-title">{t("outputTensors", { count: nodeDetail.outputs.length })}</div>
        <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
          {nodeDetail.outputs.map((out, idx) => {
            const badge = SOURCE_LABEL_KEYS[out.shape_source] || SOURCE_LABEL_KEYS.unknown;
            return (
              <div key={idx} className="card-subtle">
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
                  <span className="mono" style={{ fontWeight: 600, fontSize: 11.5, wordBreak: "break-all" }}>
                    [{idx}] {out.name}
                  </span>
                  <span className={`badge ${badge.cls}`}>{t(badge.key)}</span>
                </div>
                <div className="mono" style={{ fontSize: 11, color: "var(--text-secondary)", marginTop: 2 }}>
                  Shape: [{out.shape.join(", ")}] · {out.dtype}
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Attributes */}
      <div className="card">
        <div className="section-title">{t("opAttributes", { count: nodeDetail.attributes.length })}</div>
        {nodeDetail.attributes.length === 0 ? (
          <div style={{ fontSize: 11.5, color: "var(--text-muted)" }}>{t("noAttributes")}</div>
        ) : (
          <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
            {nodeDetail.attributes.map((a) => (
              <div key={a.name} className="mono" style={{ fontSize: 11.5, display: "flex", justifyContent: "space-between", gap: 8, padding: "2px 0", borderBottom: "1px dashed var(--border-hairline)" }}>
                <span>
                  {a.name} <span style={{ color: "var(--text-muted)", fontSize: 10.5 }}>({a.type})</span>
                </span>
                <span>
                  {Array.isArray(a.value) ? `[${a.value.join(", ")}]` : String(a.value)}
                  {a.is_default ? ` ${t("defaultTag")}` : ""}
                </span>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Dynamic shape override / static shape inference */}
      {modelSummary && modelSummary.inputs.length > 0 && (
        <div className="card">
          <div className="section-title">{t("staticInferTitle")}</div>
          <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            {modelSummary.inputs.map((inp) => (
              <div key={inp.name} style={{ display: "flex", alignItems: "center", gap: 6 }}>
                <span className="mono" style={{ fontSize: 11, minWidth: 80 }}>{inp.name}</span>
                <input
                  className="input-box mono"
                  style={{ flex: 1, height: 26, fontSize: 11 }}
                  value={overrideTexts[inp.name] ?? inp.shape.join(", ")}
                  onChange={(e) => setOverrideTexts({ ...overrideTexts, [inp.name]: e.target.value })}
                  placeholder={t("staticInferPlaceholder")}
                />
              </div>
            ))}
            <button className="btn btn-primary" style={{ alignSelf: "flex-start" }} onClick={handleRunInfer}>
              {t("runStaticInfer")}
            </button>
          </div>
        </div>
      )}

      {/* Upstream / Downstream quick jump */}
      <div className="card">
        <div className="section-title">{t("neighborsTitle")}</div>
        <div style={{ display: "flex", flexWrap: "wrap", gap: 4 }}>
          {nodeDetail.upstream_node_ids.filter((id) => id.startsWith("node_")).map((id) => (
            <button key={`up_${id}`} className="btn" style={{ height: 23, fontSize: 11 }} onClick={() => onJumpToNode(id)}>
              {t("upstreamBtn", { id })}
            </button>
          ))}
          {nodeDetail.downstream_node_ids.filter((id) => id.startsWith("node_")).map((id) => (
            <button key={`dn_${id}`} className="btn" style={{ height: 23, fontSize: 11 }} onClick={() => onJumpToNode(id)}>
              {t("downstreamBtn", { id })}
            </button>
          ))}
        </div>
      </div>
    </div>
  );
};
