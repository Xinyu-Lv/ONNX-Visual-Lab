import React, { useEffect, useRef, useState } from "react";
import { Search, X } from "lucide-react";
import { api } from "../api/client";
import type { CatalogOperator, CatalogSearchHit, CategorySummary } from "../types/onnx";
import { useI18n } from "../i18n";

interface GlobalSearchModalProps {
  open: boolean;
  onClose: () => void;
  categories: CategorySummary[];
  onSelectOperator: (op: CatalogOperator) => void;
}

export const GlobalSearchModal: React.FC<GlobalSearchModalProps> = ({
  open,
  onClose,
  categories,
  onSelectOperator,
}) => {
  const { lang, t } = useI18n();
  const [query, setQuery] = useState("");
  const [category, setCategory] = useState("");
  const [opsetStr, setOpsetStr] = useState("");
  const [hits, setHits] = useState<CatalogSearchHit[]>([]);
  const [activeIndex, setActiveIndex] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (categories.length > 0 && (!category || !categories.some((c) => c.name === category))) {
      setCategory(categories[0].name);
    }
  }, [categories, category]);

  useEffect(() => {
    if (open) {
      setTimeout(() => inputRef.current?.focus(), 20);
    }
  }, [open]);

  useEffect(() => {
    if (!open) return;
    let cancelled = false;
    const opsetNum = opsetStr.trim() ? Number(opsetStr.trim()) : undefined;
    const allCat = categories[0]?.name;
    api
      .searchCatalog({
        q: query,
        category: !category || category === allCat ? undefined : category,
        opset: opsetNum && !Number.isNaN(opsetNum) ? opsetNum : undefined,
        limit: 40,
        lang,
      })
      .then((res) => {
        if (!cancelled) {
          setHits(res.hits);
          setActiveIndex(0);
        }
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [open, query, category, opsetStr, lang, categories]);

  if (!open) return null;

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "Escape") {
      e.preventDefault();
      onClose();
    } else if (e.key === "ArrowDown") {
      e.preventDefault();
      setActiveIndex((idx) => Math.min(Math.max(hits.length - 1, 0), idx + 1));
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setActiveIndex((idx) => Math.max(0, idx - 1));
    } else if (e.key === "Enter" && hits[activeIndex]) {
      e.preventDefault();
      onSelectOperator(hits[activeIndex].operator);
      onClose();
    }
  };

  const renderHighlighted = (text: string, q: string) => {
    const trimmed = q.trim();
    if (!trimmed) return text;
    const idx = text.toLowerCase().indexOf(trimmed.toLowerCase());
    if (idx < 0) return text;
    return (
      <>
        {text.slice(0, idx)}
        <mark className="hit-mark">{text.slice(idx, idx + trimmed.length)}</mark>
        {text.slice(idx + trimmed.length)}
      </>
    );
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal-card" onClick={(e) => e.stopPropagation()} onKeyDown={handleKeyDown}>
        <div style={{ display: "flex", alignItems: "center", gap: 8, padding: "10px 12px", borderBottom: "1px solid var(--border-hairline)" }}>
          <Search size={16} color="var(--text-muted)" />
          <input
            ref={inputRef}
            className="input-box"
            style={{ border: "none", background: "transparent", fontSize: 14, flex: 1 }}
            placeholder={t("globalSearchPlaceholder")}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
          <select className="select-box" value={category} onChange={(e) => setCategory(e.target.value)}>
            {categories.map((c) => (
              <option key={c.name} value={c.name}>{c.name}</option>
            ))}
          </select>
          <input
            className="input-box mono"
            style={{ width: 84 }}
            placeholder={t("opsetPlaceholder")}
            value={opsetStr}
            onChange={(e) => setOpsetStr(e.target.value)}
          />
          <button className="btn btn-icon" onClick={onClose} title={t("closeEsc")}>
            <X size={14} />
          </button>
        </div>

        <div style={{ overflowY: "auto", padding: 8, display: "flex", flexDirection: "column", gap: 3 }}>
          {hits.map((h, i) => {
            const op = h.operator;
            const active = i === activeIndex;
            return (
              <div
                key={`${op.domain}_${op.op_type}`}
                className={`op-list-item ${active ? "active" : ""}`}
                onMouseEnter={() => setActiveIndex(i)}
                onClick={() => {
                  onSelectOperator(op);
                  onClose();
                }}
              >
                <div style={{ flex: 1, minWidth: 0 }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                    <span className="mono" style={{ fontWeight: 700, fontSize: 13 }}>
                      {renderHighlighted(op.op_type, query)}
                    </span>
                    {op.zh_name !== op.op_type && (
                      <span style={{ fontSize: 12.5, fontWeight: 600 }}>
                        {renderHighlighted(op.zh_name, query)}
                      </span>
                    )}
                    <span className={`badge ${op.support_status === "demo" ? "badge-demo" : "badge-doc"}`}>
                      {op.support_status === "demo" ? t("statusDemo") : t("statusDocOnly")}
                    </span>
                  </div>
                  <div style={{ fontSize: 11.5, color: "var(--text-secondary)", marginTop: 2 }}>
                    {op.summary_zh}
                  </div>
                  {op.aliases.length > 0 && (
                    <div style={{ fontSize: 11, color: "var(--text-muted)", marginTop: 2 }}>
                      {t("aliasesPrefix")}{op.aliases.map((a, ai) => (
                        <span key={a}>{ai > 0 ? " · " : ""}{renderHighlighted(a, query)}</span>
                      ))}
                    </div>
                  )}
                </div>
                <div className="mono" style={{ fontSize: 11, color: "var(--text-muted)" }}>
                  Opset {op.since_version}
                </div>
              </div>
            );
          })}
          {hits.length === 0 && (
            <div style={{ padding: 24, textAlign: "center", color: "var(--text-muted)" }}>
              {t("noSearchResults")}
            </div>
          )}
        </div>

        <div style={{ padding: "6px 12px", borderTop: "1px solid var(--border-hairline)", fontSize: 11, color: "var(--text-muted)", display: "flex", justifyContent: "space-between" }}>
          <span>{t("searchFooterHint")}</span>
          <span>{t("searchTotalResults", { count: hits.length })}</span>
        </div>
      </div>
    </div>
  );
};
