import React, { useMemo, useState } from "react";
import type { StepHighlight, TensorData } from "../types/onnx";
import { useI18n } from "../i18n";

interface TensorGridProps {
  tensor: TensorData;
  tensorId?: string;
  titlePrefix?: string;
  /** Map of "c0,c1,..." -> written value; if provided and a cell key is missing, render placeholder "·" */
  writtenMap?: Map<string, number | boolean> | null;
  highlights?: StepHighlight[];
  lockedKey?: string | null;
  relatedKeys?: Set<string>;
  diffCoordKeys?: Set<string>;
  writingKeys?: Set<string>;
  writeEpoch?: string;
  forceLinear?: boolean;
  onCellClick?: (tensorId: string, coords: number[], linearIdx: number, value: number | boolean | null) => void;
}

function formatVal(val: number | boolean | undefined | null, dtype: string): string {
  if (val === undefined || val === null) return "·";
  if (typeof val === "boolean") return val ? "T" : "F";
  if (dtype === "BOOL") return val ? "T" : "F";
  if (Number.isInteger(val)) return String(val);
  return Number(val.toFixed(3)).toString();
}

function coordsKey(coords: number[]): string {
  return coords.join(",");
}

function computeLinear(coords: number[], shape: number[]): number {
  let idx = 0;
  let stride = 1;
  for (let i = shape.length - 1; i >= 0; i--) {
    idx += (coords[i] ?? 0) * stride;
    stride *= Math.max(shape[i], 1);
  }
  return idx;
}

export const TensorGrid: React.FC<TensorGridProps> = ({
  tensor,
  tensorId,
  titlePrefix,
  writtenMap,
  highlights = [],
  lockedKey,
  relatedKeys,
  diffCoordKeys,
  writingKeys,
  writeEpoch,
  forceLinear = false,
  onCellClick,
}) => {
  const { t } = useI18n();
  const tid = tensorId || tensor.name;
  const [viewMode, setViewMode] = useState<"nd" | "linear">(forceLinear ? "linear" : "nd");
  const [hoverInfo, setHoverInfo] = useState<string | null>(null);

  const hlByCoord = useMemo(() => {
    const m = new Map<string, StepHighlight>();
    for (const h of highlights) {
      if (h.tensor_id === tid) {
        m.set(coordsKey(h.coords), h);
      }
    }
    return m;
  }, [highlights, tid]);

  const shape = tensor.shape;
  const total = tensor.size;

  const renderCell = (coords: number[], linIdx: number) => {
    const ck = coordsKey(coords);
    const fullKey = `${tid}:${ck}`;
    const isUnwritten = writtenMap ? !writtenMap.has(ck) : false;
    const rawVal = writtenMap
      ? writtenMap.get(ck)
      : (tensor.flat[linIdx] as number | boolean | undefined);

    const hl = hlByCoord.get(ck);
    const isLocked = lockedKey === fullKey;
    const isRelated = relatedKeys?.has(fullKey) ?? false;
    const isDiff = diffCoordKeys?.has(ck) ?? false;
    const isWriting = writingKeys?.has(fullKey) ?? false;

    const grpClass = hl ? `grp-${hl.group_id}` : "";
    const cls = [
      "tensor-cell mono",
      isUnwritten ? "unwritten" : "",
      grpClass,
      isWriting ? "cell-writing" : "",
      isLocked ? "locked-primary" : "",
      !isLocked && isRelated ? "locked-related" : "",
    ]
      .filter(Boolean)
      .join(" ");

    const displayStr = isUnwritten ? "·" : formatVal(rawVal, tensor.dtype);
    const tip = t("cellTip", {
      tid,
      coords: ck,
      lin: linIdx,
      val: isUnwritten ? t("unwrittenText") : String(rawVal),
    });

    return (
      <td
        key={isWriting && writeEpoch ? `${ck}_${writeEpoch}` : ck}
        className={cls}
        style={isDiff && !hl ? { background: "var(--warn-soft)", borderColor: "var(--warn-border)" } : undefined}
        title={tip}
        onMouseEnter={() => setHoverInfo(tip)}
        onMouseLeave={() => setHoverInfo(null)}
        onClick={() => onCellClick?.(tid, coords, linIdx, isUnwritten ? null : (rawVal ?? null))}
      >
        {hl?.label && <span className="cell-badge">{hl.label}</span>}
        {displayStr}
      </td>
    );
  };

  const renderND = () => {
    if (shape.length === 0) {
      return (
        <table className="matrix-table">
          <tbody>
            <tr>{renderCell([], 0)}</tr>
          </tbody>
        </table>
      );
    }
    if (shape.length === 1) {
      return (
        <table className="matrix-table">
          <tbody>
            <tr>{Array.from({ length: shape[0] }, (_, i) => renderCell([i], i))}</tr>
          </tbody>
        </table>
      );
    }
    if (shape.length === 2) {
      const [rows, cols] = shape;
      return (
        <table className="matrix-table">
          <tbody>
            {Array.from({ length: rows }, (_, r) => (
              <tr key={r}>
                {Array.from({ length: cols }, (_, c) => renderCell([r, c], r * cols + c))}
              </tr>
            ))}
          </tbody>
        </table>
      );
    }
    if (shape.length === 3) {
      const [cCount, rows, cols] = shape;
      return (
        <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
          {Array.from({ length: cCount }, (_, ch) => (
            <div key={ch} style={{ border: "1px solid var(--border-hairline)", borderRadius: 4, padding: 4, background: "var(--bg-panel)" }}>
              <div className="mono" style={{ fontSize: 10.5, color: "var(--text-muted)", marginBottom: 2 }}>
                [{ch}, :, :]
              </div>
              <table className="matrix-table">
                <tbody>
                  {Array.from({ length: rows }, (_, r) => (
                    <tr key={r}>
                      {Array.from({ length: cols }, (_, c) =>
                        renderCell([ch, r, c], computeLinear([ch, r, c], shape))
                      )}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ))}
        </div>
      );
    }

    // 4D [N, C, H, W] (or >4D slices)
    const nCount = shape[0];
    const cCount = shape[1];
    const rows = shape[shape.length - 2];
    const cols = shape[shape.length - 1];
    const maxSlices = 16;
    const slices: { n: number; c: number }[] = [];
    for (let ni = 0; ni < nCount; ni++) {
      for (let ci = 0; ci < cCount; ci++) {
        if (slices.length < maxSlices) slices.push({ n: ni, c: ci });
      }
    }

    return (
      <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
        {slices.map(({ n, c }) => (
          <div key={`${n}_${c}`} style={{ border: "1px solid var(--border-hairline)", borderRadius: 4, padding: 5, background: "var(--bg-panel)" }}>
            <div className="mono" style={{ fontSize: 10.5, color: "var(--text-muted)", marginBottom: 2 }}>
              N{n} · C{c}
            </div>
            <table className="matrix-table">
              <tbody>
                {Array.from({ length: rows }, (_, r) => (
                  <tr key={r}>
                    {Array.from({ length: cols }, (_, col) =>
                      renderCell([n, c, r, col], computeLinear([n, c, r, col], shape))
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ))}
        {nCount * cCount > maxSlices && (
          <div style={{ fontSize: 11, color: "var(--text-muted)", alignSelf: "center" }}>
            {t("onlyShownSlices", { max: maxSlices, total: nCount * cCount })}
          </div>
        )}
      </div>
    );
  };

  const renderLinear = () => {
    const capped = Math.min(total, 64);
    return (
      <div style={{ display: "flex", flexWrap: "wrap", gap: 3 }}>
        <table className="matrix-table">
          <tbody>
            <tr>
              {Array.from({ length: capped }, (_, lin) => {
                const coords: number[] = [];
                let rem = lin;
                for (let i = shape.length - 1; i >= 0; i--) {
                  const dim = Math.max(shape[i], 1);
                  coords.unshift(rem % dim);
                  rem = Math.floor(rem / dim);
                }
                return renderCell(coords, lin);
              })}
            </tr>
          </tbody>
        </table>
        {total > capped && (
          <div style={{ fontSize: 11, color: "var(--text-muted)" }}>{t("onlyShownLinear", { max: capped, total })}</div>
        )}
      </div>
    );
  };

  return (
    <div className={`tensor-block role-${tensor.role}`}>
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6, marginBottom: 6 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
          <span className="mono" style={{ fontWeight: 700, fontSize: 12 }}>
            {titlePrefix ? `${titlePrefix} ` : ""}
            {tid}
          </span>
          <span className="mono" style={{ fontSize: 11, color: "var(--text-secondary)" }}>
            [{shape.join(", ")}] · {tensor.dtype}
          </span>
        </div>

        {!forceLinear && shape.length > 1 && total <= 128 && (
          <button
            className="btn"
            style={{ height: 21, padding: "0 6px", fontSize: 10.5 }}
            onClick={() => setViewMode((m) => (m === "nd" ? "linear" : "nd"))}
          >
            {viewMode === "nd" ? t("viewLinear") : t("viewMatrix")}
          </button>
        )}
      </div>

      <div style={{ overflowX: "auto", paddingBottom: 2 }}>
        {viewMode === "linear" ? renderLinear() : renderND()}
      </div>

      {hoverInfo && (
        <div className="mono" style={{ fontSize: 10.5, color: "var(--accent)", marginTop: 4 }}>
          {hoverInfo}
        </div>
      )}
    </div>
  );
};
