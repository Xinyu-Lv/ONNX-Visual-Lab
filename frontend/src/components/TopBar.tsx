import React, { useEffect, useRef, useState } from "react";
import {
  FolderOpen,
  Search,
  ZoomIn,
  ZoomOut,
  Maximize2,
  RotateCcw,
  Sun,
  Moon,
  BookOpen,
  Network,
  ChevronDown,
  Languages,
} from "lucide-react";
import type { SampleModelItem } from "../types/onnx";
import { useI18n } from "../i18n";

interface TopBarProps {
  mode: "learn" | "model";
  onModeChange: (m: "learn" | "model") => void;
  hasModel: boolean;
  samples: SampleModelItem[];
  onUploadFiles: (files: FileList) => void;
  onOpenSample: (name: string) => void;
  onOpenGlobalSearch: () => void;
  onZoomIn: () => void;
  onZoomOut: () => void;
  onFitView: () => void;
  onResetAll: () => void;
  theme: "light" | "dark";
  onToggleTheme: () => void;
  openPickerSeq: number;
}

export const TopBar: React.FC<TopBarProps> = ({
  mode,
  onModeChange,
  hasModel,
  samples,
  onUploadFiles,
  onOpenSample,
  onOpenGlobalSearch,
  onZoomIn,
  onZoomOut,
  onFitView,
  onResetAll,
  theme,
  onToggleTheme,
  openPickerSeq,
}) => {
  const { lang, setLang, t } = useI18n();
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [sampleOpen, setSampleOpen] = useState(false);

  useEffect(() => {
    if (openPickerSeq > 0) {
      fileInputRef.current?.click();
    }
  }, [openPickerSeq]);

  return (
    <header className="topbar">
      <div className="topbar-group">
        <div className="brand">
          <span className="brand-mark mono">OX</span>
          <span>{t("brandName")}</span>
        </div>

        <input
          ref={fileInputRef}
          type="file"
          multiple
          accept=".onnx,.data,.bin,.pb"
          style={{ display: "none" }}
          onChange={(e) => {
            if (e.target.files && e.target.files.length > 0) {
              onUploadFiles(e.target.files);
              e.target.value = "";
            }
          }}
        />
        <button className="btn" title={t("openModelTitle")} onClick={() => fileInputRef.current?.click()}>
          <FolderOpen size={14} />
          {t("openModel")}
          <kbd
            className="mono"
            style={{
              fontSize: 10,
              padding: "0 4px",
              borderRadius: 3,
              background: "var(--bg-subtle)",
              border: "1px solid var(--border-hairline)",
            }}
          >
            Ctrl+O
          </kbd>
        </button>

        <div style={{ position: "relative" }}>
          <button className="btn" onClick={() => setSampleOpen((v) => !v)} title={t("sampleModelsTitle")}>
            {t("sampleModels")}
            <ChevronDown size={13} />
          </button>
          {sampleOpen && (
            <div
              className="card"
              style={{
                position: "absolute",
                top: "34px",
                left: 0,
                width: 280,
                zIndex: 50,
                padding: 6,
                boxShadow: "var(--shadow-md)",
              }}
            >
              <div style={{ fontSize: 11, color: "var(--text-muted)", padding: "3px 6px" }}>
                {t("builtinSamplesHint")}
              </div>
              {samples.map((s) => (
                <button
                  key={s.name}
                  className="op-list-item"
                  onClick={() => {
                    setSampleOpen(false);
                    onOpenSample(s.name);
                  }}
                >
                  <span className="mono" style={{ fontSize: 11.5 }}>{s.filename}</span>
                  <span style={{ fontSize: 11, color: "var(--text-muted)" }}>
                    {(s.size_bytes / 1024).toFixed(1)} KB
                  </span>
                </button>
              ))}
              {samples.length === 0 && (
                <div style={{ padding: 6, fontSize: 11, color: "var(--text-muted)" }}>{t("noSamples")}</div>
              )}
            </div>
          )}
        </div>

        <div className="segmented" style={{ marginLeft: 4 }}>
          <button className={mode === "learn" ? "active" : ""} onClick={() => onModeChange("learn")}>
            <span style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
              <BookOpen size={13} /> {t("modeLearn")}
            </span>
          </button>
          <button
            className={mode === "model" ? "active" : ""}
            onClick={() => onModeChange("model")}
            disabled={!hasModel}
            title={hasModel ? t("modeModel") : t("modeModelDisabledTip")}
          >
            <span style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
              <Network size={13} /> {t("modeModel")}
            </span>
          </button>
        </div>
      </div>

      <div className="topbar-group">
        <button className="btn" onClick={onOpenGlobalSearch} title={t("searchOpsTitle")}>
          <Search size={13} />
          <span>{t("searchOpsBtn")}</span>
          <kbd
            className="mono"
            style={{
              fontSize: 10,
              padding: "1px 4px",
              borderRadius: 3,
              background: "var(--bg-subtle)",
              border: "1px solid var(--border-hairline)",
            }}
          >
            Ctrl+K
          </kbd>
        </button>

        <button className="btn btn-icon" onClick={onZoomOut} title={t("zoomOut")}>
          <ZoomOut size={14} />
        </button>
        <button className="btn btn-icon" onClick={onZoomIn} title={t("zoomIn")}>
          <ZoomIn size={14} />
        </button>
        <button className="btn btn-icon" onClick={onFitView} title={t("fitView")}>
          <Maximize2 size={14} />
        </button>
        <button className="btn" onClick={onResetAll} title={t("resetTitle")}>
          <RotateCcw size={13} /> {t("reset")}
        </button>

        {/* Language Toggle */}
        <div className="segmented" title={t("langLabel")}>
          <button
            className={lang === "zh-CN" ? "active" : ""}
            onClick={() => setLang("zh-CN")}
            data-testid="lang-zh"
          >
            <span style={{ display: "inline-flex", alignItems: "center", gap: 3 }}>
              <Languages size={12} /> {t("langZh")}
            </span>
          </button>
          <button
            className={lang === "en" ? "active" : ""}
            onClick={() => setLang("en")}
            data-testid="lang-en"
          >
            {t("langEn")}
          </button>
        </div>

        <button
          className="btn btn-icon"
          onClick={onToggleTheme}
          title={theme === "light" ? t("switchToDark") : t("switchToLight")}
        >
          {theme === "light" ? <Moon size={14} /> : <Sun size={14} />}
        </button>
      </div>
    </header>
  );
};
