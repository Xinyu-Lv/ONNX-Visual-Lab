import React, { useState } from "react";
import { ExternalLink } from "lucide-react";
import type { ExplainPayload } from "../types/onnx";
import { MathFormula } from "./MathFormula";
import { useI18n } from "../i18n";

interface ExplainTabsProps {
  explain: ExplainPayload;
}

export const ExplainTabs: React.FC<ExplainTabsProps> = ({ explain }) => {
  const { t } = useI18n();
  const [tab, setTab] = useState<"principle" | "code" | "deploy">("principle");
  const [codeLang, setCodeLang] = useState<"numpy" | "pytorch" | "cpp">("numpy");

  return (
    <div className="card" style={{ display: "flex", flexDirection: "column", gap: 8 }}>
      <div className="section-title">
        <span>{t("explainTitle")}</span>
        {explain.onnx_doc_url && (
          <a
            href={explain.onnx_doc_url}
            target="_blank"
            rel="noreferrer"
            style={{ fontSize: 11, color: "var(--accent)", display: "inline-flex", alignItems: "center", gap: 3, textDecoration: "none" }}
          >
            {t("officialDoc")} <ExternalLink size={11} />
          </a>
        )}
      </div>

      <div className="segmented" style={{ alignSelf: "flex-start" }}>
        <button className={tab === "principle" ? "active" : ""} onClick={() => setTab("principle")}>{t("tabPrinciple")}</button>
        <button className={tab === "code" ? "active" : ""} onClick={() => setTab("code")}>{t("tabCode")}</button>
        <button className={tab === "deploy" ? "active" : ""} onClick={() => setTab("deploy")}>{t("tabDeploy")}</button>
      </div>

      {tab === "principle" && (
        <div style={{ display: "flex", flexDirection: "column", gap: 8, fontSize: 12 }}>
          <div style={{ whiteSpace: "pre-line", color: "var(--text-primary)" }}>{explain.principle_zh}</div>
          {explain.formulas_latex.length > 0 && (
            <div className="card-subtle" style={{ overflowX: "auto" }}>
              {explain.formulas_latex.map((f, i) => (
                <div key={i} style={{ padding: "4px 0" }}>
                  <MathFormula latex={f} displayMode />
                </div>
              ))}
            </div>
          )}
          <div className="mono" style={{ fontSize: 11.5, color: "var(--text-secondary)" }}>
            <strong>{t("shapeDerivation")}</strong>{explain.shape_derivation_zh}
          </div>
          <div style={{ fontSize: 11.5, color: "var(--text-secondary)" }}>
            <strong>{t("dtypeRules")}</strong>{explain.dtype_rules_zh}
          </div>
        </div>
      )}

      {tab === "code" && (
        <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
          <div className="segmented" style={{ alignSelf: "flex-start" }}>
            <button className={codeLang === "numpy" ? "active" : ""} onClick={() => setCodeLang("numpy")}>NumPy</button>
            <button className={codeLang === "pytorch" ? "active" : ""} onClick={() => setCodeLang("pytorch")}>PyTorch</button>
            <button className={codeLang === "cpp" ? "active" : ""} onClick={() => setCodeLang("cpp")}>{t("codeCpp")}</button>
          </div>
          <pre className="code-block mono">
            {codeLang === "numpy"
              ? explain.code_numpy
              : codeLang === "pytorch"
              ? explain.code_pytorch
              : explain.code_cpp}
          </pre>
        </div>
      )}

      {tab === "deploy" && (
        <div style={{ display: "flex", flexDirection: "column", gap: 8, fontSize: 12 }}>
          <div className="card-subtle mono" style={{ fontSize: 11.5, display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6 }}>
            <div>{t("statInputs", { n: explain.param_stats.input_elements })}</div>
            <div>{t("statOutputs", { n: explain.param_stats.output_elements })}</div>
            <div>{t("statParams", { n: explain.param_stats.trainable_params })}</div>
            <div>{t("statMacs", { n: explain.param_stats.estimated_macs ?? 0 })}</div>
          </div>
          {explain.param_stats.notes_zh && (
            <div style={{ fontSize: 11.5, color: "var(--text-secondary)" }}>{explain.param_stats.notes_zh}</div>
          )}
          <div className="info-banner" style={{ whiteSpace: "pre-line" }}>
            {explain.deployment_notes_zh}
          </div>
        </div>
      )}
    </div>
  );
};
