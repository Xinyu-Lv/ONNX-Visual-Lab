import React, { useEffect, useMemo, useState } from "react";
import { Star, Clock, AlertTriangle, Cpu } from "lucide-react";
import type { CatalogOperator, CategorySummary, CoverageSummary, ModelSummary, NodeSearchHit } from "../types/onnx";
import { useI18n } from "../i18n";

interface LeftSidebarProps {
  activeTab: "catalog" | "model";
  onTabChange: (tab: "catalog" | "model") => void;
  operators: CatalogOperator[];
  categories: CategorySummary[];
  coverageSummary: CoverageSummary | null;
  selectedOpType: string;
  onSelectOperator: (op: CatalogOperator) => void;
  favorites: string[];
  onToggleFavorite: (opType: string) => void;
  recents: string[];
  modelSummary: ModelSummary | null;
  onFilterModelOpType: (opType: string) => void;
  modelHits: NodeSearchHit[];
  selectedNodeId: string | null;
  onSelectModelNode: (nodeId: string) => void;
}

function highlightText(text: string, query: string): React.ReactNode {
  const q = query.trim();
  if (!q) return text;
  const idx = text.toLowerCase().indexOf(q.toLowerCase());
  if (idx < 0) return text;
  return (
    <>
      {text.slice(0, idx)}
      <mark className="hit-mark">{text.slice(idx, idx + q.length)}</mark>
      {text.slice(idx + q.length)}
    </>
  );
}

export const LeftSidebar: React.FC<LeftSidebarProps> = ({
  activeTab,
  onTabChange,
  operators,
  categories,
  coverageSummary,
  selectedOpType,
  onSelectOperator,
  favorites,
  onToggleFavorite,
  recents,
  modelSummary,
  onFilterModelOpType,
  modelHits,
  selectedNodeId,
  onSelectModelNode,
}) => {
  const { lang, t } = useI18n();
  const [query, setQuery] = useState("");
  const [category, setCategory] = useState<string>("");
  const [filterMode, setFilterMode] = useState<"all" | "demo" | "doc_only" | "favorites">("all");

  // Keep selected category aligned when categories list refreshes across language switches
  useEffect(() => {
    if (categories.length === 0) return;
    if (!category || !categories.some((c) => c.name === category)) {
      setCategory(categories[0].name);
    }
  }, [categories, category]);

  const allCategoryName = categories[0]?.name || (lang === "en" ? "All" : "全部");

  const filteredOps = useMemo(() => {
    const q = query.trim().toLowerCase();
    return operators
      .filter((op) => {
        if (category && category !== allCategoryName && !op.categories.includes(category)) return false;
        if (filterMode === "demo" && op.support_status !== "demo") return false;
        if (filterMode === "doc_only" && op.support_status !== "doc_only") return false;
        if (filterMode === "favorites" && !favorites.includes(op.op_type)) return false;
        if (!q) return true;
        return (
          op.op_type.toLowerCase().includes(q) ||
          op.zh_name.toLowerCase().includes(q) ||
          op.aliases.some((a) => a.toLowerCase().includes(q)) ||
          op.summary_zh.toLowerCase().includes(q) ||
          op.doc_summary.toLowerCase().includes(q)
        );
      })
      .sort((a, b) => {
        if (!q) return 0;
        const aExact = a.op_type.toLowerCase() === q || a.zh_name.toLowerCase() === q ? 0 : 1;
        const bExact = b.op_type.toLowerCase() === q || b.zh_name.toLowerCase() === q ? 0 : 1;
        if (aExact !== bExact) return aExact - bExact;
        const aDemo = a.support_status === "demo" ? 0 : 1;
        const bDemo = b.support_status === "demo" ? 0 : 1;
        return aDemo - bDemo;
      });
  }, [operators, category, allCategoryName, filterMode, favorites, query]);

  const recentOps = useMemo(
    () => recents.map((r) => operators.find((o) => o.op_type === r)).filter((x): x is CatalogOperator => Boolean(x)),
    [recents, operators]
  );

  return (
    <aside className="left-sidebar">
      <div className="sidebar-tabs">
        <button className={`sidebar-tab ${activeTab === "catalog" ? "active" : ""}`} onClick={() => onTabChange("catalog")}>
          {t("tabCatalog", { count: operators.length })}
        </button>
        <button
          className={`sidebar-tab ${activeTab === "model" ? "active" : ""}`}
          onClick={() => onTabChange("model")}
          disabled={!modelSummary}
        >
          {t("tabModel")} {modelSummary ? `(${modelSummary.node_count})` : ""}
        </button>
      </div>

      {activeTab === "catalog" ? (
        <div className="sidebar-body">
          {coverageSummary && (
            <div className="card-subtle" style={{ padding: "6px 8px" }}>
              <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11, fontWeight: 600 }}>
                <span>{t("coverageTitle")}</span>
                <span className="mono" style={{ color: "var(--success)" }}>
                  {coverageSummary.demo_count}/{coverageSummary.total_standard} ({coverageSummary.coverage_pct}%)
                </span>
              </div>
              <div style={{ height: 5, background: "var(--bg-panel)", borderRadius: 3, overflow: "hidden", marginTop: 4, border: "1px solid var(--border-hairline)" }}>
                <div style={{ width: `${coverageSummary.coverage_pct}%`, height: "100%", background: "var(--role-output-border)" }} />
              </div>
              <div className="mono" style={{ fontSize: 10, color: "var(--text-muted)", marginTop: 3 }}>
                {t("coverageSub", {
                  demo: coverageSummary.demo_count,
                  doc: coverageSummary.doc_only_count,
                  all: coverageSummary.total_all,
                })}
              </div>
            </div>
          )}

          <input
            className="input-box"
            placeholder={t("filterPlaceholder")}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />

          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 4 }}>
            {[
              { id: "all", label: t("filterAll") },
              { id: "demo", label: t("filterDemo") },
              { id: "doc_only", label: t("filterDocOnly") },
              { id: "favorites", label: t("filterFavorites", { count: favorites.length }) },
            ].map((item) => (
              <button
                key={item.id}
                className={`btn ${filterMode === item.id ? "btn-primary" : ""}`}
                style={{ height: 24, fontSize: 11, justifyContent: "center", padding: "0 4px" }}
                onClick={() => setFilterMode(item.id as "all" | "demo" | "doc_only" | "favorites")}
              >
                {item.label}
              </button>
            ))}
          </div>

          <select
            className="select-box"
            style={{ width: "100%" }}
            value={category || allCategoryName}
            onChange={(e) => setCategory(e.target.value)}
          >
            {categories.map((c) => (
              <option key={c.name} value={c.name}>
                {c.name}: {c.demo_count}/{c.count}{c.coverage_pct !== undefined ? ` (${c.coverage_pct}%)` : ""}
              </option>
            ))}
          </select>

          <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", fontSize: 11, color: "var(--text-muted)" }}>
            <span>{t("matchedCount", { count: filteredOps.length })}</span>
          </div>

          {recentOps.length > 0 && !query && (!category || category === allCategoryName) && filterMode === "all" && (
            <div style={{ borderBottom: "1px solid var(--border-hairline)", paddingBottom: 6 }}>
              <div style={{ fontSize: 11, color: "var(--text-muted)", display: "flex", alignItems: "center", gap: 4, marginBottom: 4 }}>
                <Clock size={11} /> {t("recentVisited")}
              </div>
              <div style={{ display: "flex", flexWrap: "wrap", gap: 4 }}>
                {recentOps.slice(0, 6).map((op) => (
                  <button
                    key={`rec_${op.op_type}`}
                    className="btn"
                    style={{ height: 22, padding: "0 6px", fontSize: 11 }}
                    onClick={() => onSelectOperator(op)}
                  >
                    {op.op_type}
                  </button>
                ))}
              </div>
            </div>
          )}

          <div style={{ display: "flex", flexDirection: "column", gap: 2 }}>
            {filteredOps.slice(0, 250).map((op) => {
              const isFav = favorites.includes(op.op_type);
              const isSel = op.op_type === selectedOpType;
              const subLine = lang === "en" ? op.summary_zh : op.zh_name;
              return (
                <div key={`${op.domain}_${op.op_type}`} className={`op-list-item ${isSel ? "active" : ""}`} onClick={() => onSelectOperator(op)}>
                  <div style={{ minWidth: 0, flex: 1 }}>
                    <div style={{ display: "flex", alignItems: "center", gap: 5 }}>
                      <span className="mono" style={{ fontWeight: 600, fontSize: 12 }}>
                        {highlightText(op.op_type, query)}
                      </span>
                      {op.domain && (
                        <span style={{ fontSize: 10, color: "var(--text-muted)" }}>{op.domain}</span>
                      )}
                    </div>
                    <div style={{ fontSize: 11, color: "var(--text-secondary)", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                      {highlightText(subLine, query)}
                    </div>
                  </div>
                  <div style={{ display: "flex", alignItems: "center", gap: 4 }}>
                    <span className={`badge ${op.support_status === "demo" ? "badge-demo" : "badge-doc"}`}>
                      {op.support_status === "demo" ? t("statusDemo") : t("statusDocOnly")}
                    </span>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        onToggleFavorite(op.op_type);
                      }}
                      style={{
                        border: "none",
                        background: "transparent",
                        cursor: "pointer",
                        padding: 2,
                        color: isFav ? "#eab308" : "var(--text-muted)",
                      }}
                      title={isFav ? t("favRemove") : t("favAdd")}
                    >
                      <Star size={12} fill={isFav ? "#eab308" : "none"} />
                    </button>
                  </div>
                </div>
              );
            })}
            {filteredOps.length > 250 && (
              <div style={{ fontSize: 11, color: "var(--text-muted)", padding: 6, textAlign: "center" }}>
                {t("truncatedListHint")}
              </div>
            )}
          </div>
        </div>
      ) : modelSummary ? (
        <div className="sidebar-body">
          <div className="card-subtle">
            <div style={{ fontWeight: 700, fontSize: 12, marginBottom: 4, wordBreak: "break-all" }}>
              {modelSummary.filename}
            </div>
            <div className="mono" style={{ fontSize: 11, color: "var(--text-secondary)" }}>
              {t("modelIrLine", {
                ir: modelSummary.ir_version,
                nodes: modelSummary.node_count,
                inits: modelSummary.initializer_count,
                kb: (modelSummary.initializer_total_bytes / 1024).toFixed(1),
              })}
            </div>
            <div className="mono" style={{ fontSize: 11, color: "var(--text-muted)", marginTop: 3 }}>
              Opset: {Object.entries(modelSummary.opset_imports).map(([d, v]) => `${d || "ai.onnx"}:${v}`).join(", ")}
            </div>
          </div>

          {modelSummary.missing_external_files.length > 0 && (
            <div className="warn-banner">
              <div style={{ fontWeight: 700, display: "flex", alignItems: "center", gap: 4 }}>
                <AlertTriangle size={13} /> {t("missingExtTitle")}
              </div>
              <div className="mono" style={{ fontSize: 11, marginTop: 3 }}>
                {modelSummary.missing_external_files.join(", ")}
              </div>
              <div style={{ fontSize: 11, marginTop: 4 }}>
                {t("missingExtHint")}
              </div>
            </div>
          )}

          <div>
            <div className="section-title">{t("modelIO")}</div>
            {modelSummary.inputs.map((inp) => (
              <div key={inp.name} className="mono" style={{ fontSize: 11, padding: "2px 0", color: "var(--role-input-text)" }}>
                IN {inp.name}: [{inp.shape.join(", ")}] {inp.dtype}
              </div>
            ))}
            {modelSummary.outputs.map((out) => (
              <div key={out.name} className="mono" style={{ fontSize: 11, padding: "2px 0", color: "var(--role-output-text)" }}>
                OUT {out.name}: [{out.shape.join(", ")}] {out.dtype}
              </div>
            ))}
          </div>

          <div>
            <div className="section-title">
              <span>{t("opDistribution")}</span>
              <Cpu size={12} />
            </div>
            <div style={{ display: "flex", flexDirection: "column", gap: 2 }}>
              {Object.entries(modelSummary.op_counts).map(([opType, cnt]) => (
                <button key={opType} className="op-list-item" onClick={() => onFilterModelOpType(opType)}>
                  <span className="mono" style={{ fontSize: 12 }}>{opType}</span>
                  <span className="badge badge-doc mono">{cnt}</span>
                </button>
              ))}
            </div>
          </div>

          {modelHits.length > 0 && (
            <div>
              <div className="section-title">{t("modelHitsTitle", { count: modelHits.length })}</div>
              <div style={{ display: "flex", flexDirection: "column", gap: 2 }}>
                {modelHits.slice(0, 60).map((h) => (
                  <button
                    key={h.node_id}
                    className={`op-list-item ${selectedNodeId === h.node_id ? "active" : ""}`}
                    onClick={() => onSelectModelNode(h.node_id)}
                  >
                    <div style={{ minWidth: 0 }}>
                      <div className="mono" style={{ fontSize: 11.5, fontWeight: 600 }}>
                        {h.op_type} · {h.display_name}
                      </div>
                      <div style={{ fontSize: 10.5, color: "var(--text-muted)" }}>
                        {t("matchedIn", { field: h.matched_in })}: {h.matched_text}
                      </div>
                    </div>
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>
      ) : null}
    </aside>
  );
};
