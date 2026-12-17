import React, { useEffect, useState } from "react";
import { RotateCcw } from "lucide-react";
import { api } from "../api/client";
import type { FieldError, SimulationResult, TensorData } from "../types/onnx";
import { useI18n } from "../i18n";

interface ParameterEditorProps {
  sim: SimulationResult;
  onSimulate: (payload: {
    op_type: string;
    preset_id?: string | null;
    opset?: number;
    attrs: Record<string, unknown>;
    inputs: TensorData[];
  }) => void;
  onSelectPreset: (presetId: string) => void;
  onResetDefault: () => void;
}

function parseShapeInput(text: string): number[] | null {
  const cleaned = text.replace(/[\[\]()]/g, "").trim();
  if (!cleaned) return [];
  const parts = cleaned.split(/[,x×\s]+/).filter(Boolean);
  const nums = parts.map((p) => Number(p));
  if (nums.some((n) => !Number.isInteger(n))) return null;
  return nums;
}

function parseNumericArrayText(text: string, expectedLen?: number): number[] | null {
  const cleaned = text
    .replace(/[\[\]]/g, " ")
    .replace(/;/g, " ")
    .trim();
  if (!cleaned) return null;
  const tokens = cleaned.split(/[\s,]+/).filter(Boolean);
  const vals = tokens.map((t) => {
    if (t.toLowerCase() === "true" || t.toLowerCase() === "t") return 1;
    if (t.toLowerCase() === "false" || t.toLowerCase() === "f") return 0;
    return Number(t);
  });
  if (vals.some((v) => Number.isNaN(v))) return null;
  if (expectedLen !== undefined && vals.length !== expectedLen) return null;
  return vals;
}

export const ParameterEditor: React.FC<ParameterEditorProps> = ({
  sim,
  onSimulate,
  onSelectPreset,
  onResetDefault,
}) => {
  const { t } = useI18n();
  const [draftInputs, setDraftInputs] = useState<TensorData[]>(sim.inputs);
  const [draftAttrs, setDraftAttrs] = useState<Record<string, unknown>>(sim.attrs);
  const [draftOpset, setDraftOpset] = useState<number>(sim.opset);
  const [shapeTexts, setShapeTexts] = useState<Record<string, string>>({});
  const [valueTexts, setValueTexts] = useState<Record<string, string>>({});
  const [seed, setSeed] = useState<number>(42);
  const [localError, setLocalError] = useState<string | null>(null);

  useEffect(() => {
    setDraftInputs(sim.inputs);
    setDraftAttrs(sim.attrs);
    setDraftOpset(sim.opset);
    const st: Record<string, string> = {};
    const vt: Record<string, string> = {};
    sim.inputs.forEach((inp) => {
      st[inp.name] = inp.shape.join(", ");
      vt[inp.name] = inp.flat.join(", ");
    });
    setShapeTexts(st);
    setValueTexts(vt);
    setLocalError(null);
  }, [sim]);

  const errorsFor = (prefix: string): FieldError[] =>
    sim.errors.filter((e) => e.field === prefix || e.field.startsWith(prefix + "."));

  const runSim = (nextInputs: TensorData[], nextAttrs: Record<string, unknown>, nextOpset = draftOpset) => {
    setLocalError(null);
    onSimulate({
      op_type: sim.op_type,
      preset_id: sim.preset_id,
      opset: nextOpset,
      attrs: nextAttrs,
      inputs: nextInputs,
    });
  };

  const handleAttrChange = (name: string, rawVal: unknown, type: string) => {
    let parsed: unknown = rawVal;
    if (type === "int") {
      const n = Number(rawVal);
      if (Number.isNaN(n)) return;
      parsed = Math.trunc(n);
    } else if (type === "float") {
      const n = Number(rawVal);
      if (Number.isNaN(n)) return;
      parsed = n;
    } else if (type === "ints") {
      if (typeof rawVal === "string") {
        const arr = parseShapeInput(rawVal);
        if (!arr) return;
        parsed = arr;
      }
    } else if (type === "floats") {
      if (typeof rawVal === "string") {
        const arr = parseNumericArrayText(rawVal);
        if (!arr) return;
        parsed = arr;
      }
    }
    const next = { ...draftAttrs, [name]: parsed };
    setDraftAttrs(next);
    runSim(draftInputs, next);
  };

  const handleFillTensor = async (idx: number, mode: string) => {
    const td = draftInputs[idx];
    const targetShape = parseShapeInput(shapeTexts[td.name] ?? td.shape.join(","));
    if (!targetShape || targetShape.length === 0 || targetShape.some((d) => d <= 0)) {
      setLocalError(t("errBadShape", { name: td.name, text: shapeTexts[td.name] ?? "" }));
      return;
    }
    try {
      const generated = await api.generateTensor({
        name: td.name,
        shape: targetShape,
        dtype: td.dtype,
        role: td.role,
        mode,
        seed,
        low: td.dtype === "FLOAT" ? -4.0 : -5,
        high: td.dtype === "FLOAT" ? 5.0 : 8,
      });
      const nextInputs = draftInputs.map((item, i) => (i === idx ? generated : item));
      setDraftInputs(nextInputs);
      runSim(nextInputs, draftAttrs);
    } catch (err) {
      setLocalError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleApplyTensorEdits = async (idx: number) => {
    const td = draftInputs[idx];
    const newShape = parseShapeInput(shapeTexts[td.name] ?? "");
    if (!newShape) {
      setLocalError(t("errBadShapeFmt", { name: td.name }));
      return;
    }

    // Special case: Reshape's 2nd input `shape` can contain -1 or 0
    if (sim.op_type === "Reshape" && td.name === "shape") {
      const vals = parseNumericArrayText(valueTexts[td.name] ?? "");
      if (!vals) {
        setLocalError(t("errBadReshapeTarget"));
        return;
      }
      const nextTd: TensorData = {
        ...td,
        shape: [vals.length],
        flat: vals.map((v) => Math.trunc(v)),
        data: vals.map((v) => Math.trunc(v)),
        size: vals.length,
      };
      const nextInputs = draftInputs.map((item, i) => (i === idx ? nextTd : item));
      setDraftInputs(nextInputs);
      runSim(nextInputs, draftAttrs);
      return;
    }

    if (td.shape.length > 0 && newShape.some((d) => d <= 0)) {
      setLocalError(t("errNonPositiveDims", { name: td.name, shape: newShape.join(", ") }));
      return;
    }
    const newTotal = newShape.length === 0 ? 1 : newShape.reduce((a, b) => a * b, 1);
    const parsedVals = parseNumericArrayText(valueTexts[td.name] ?? "");

    let finalVals: (number | boolean)[];
    if (parsedVals && parsedVals.length === newTotal) {
      finalVals = td.dtype === "BOOL" ? parsedVals.map((v) => Boolean(v)) : parsedVals;
    } else if (parsedVals && parsedVals.length !== newTotal && newTotal === td.size) {
      setLocalError(t("errCountMismatch", { got: parsedVals.length, expected: newTotal }));
      return;
    } else {
      // Shape changed -> regenerate sequential data of newTotal elements
      try {
        const gen = await api.generateTensor({
          name: td.name,
          shape: newShape,
          dtype: td.dtype,
          role: td.role,
          mode: "sequential",
          seed,
        });
        const nextInputs = draftInputs.map((item, i) => (i === idx ? gen : item));
        setDraftInputs(nextInputs);
        runSim(nextInputs, draftAttrs);
        return;
      } catch (err) {
        setLocalError(err instanceof Error ? err.message : String(err));
        return;
      }
    }

    const nextTd: TensorData = {
      ...td,
      shape: newShape,
      flat: finalVals,
      data: finalVals,
      size: newTotal,
    };
    const nextInputs = draftInputs.map((item, i) => (i === idx ? nextTd : item));
    setDraftInputs(nextInputs);
    runSim(nextInputs, draftAttrs);
  };

  const handleToggleBias = async () => {
    const hasBias = draftInputs.length >= 3;
    if (hasBias) {
      const nextInputs = draftInputs.slice(0, 2);
      setDraftInputs(nextInputs);
      runSim(nextInputs, draftAttrs);
    } else {
      const w = draftInputs[1];
      const group = Number(draftAttrs.group ?? 1);
      const cOut = sim.op_type === "ConvTranspose" ? (w.shape[1] ?? 1) * group : (w.shape[0] ?? 1);
      const bGen = await api.generateTensor({
        name: "B",
        shape: [cOut],
        dtype: draftInputs[0].dtype,
        role: "bias",
        mode: "ones",
        seed,
      });
      const nextInputs = [...draftInputs, bGen];
      setDraftInputs(nextInputs);
      runSim(nextInputs, draftAttrs);
    }
  };

  return (
    <div className="card" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
      <div className="section-title">
        <span>{t("paramEditorTitle")}</span>
        <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
          <span style={{ fontSize: 11, fontWeight: 400, color: "var(--text-muted)" }}>{t("seedLabel")}</span>
          <input
            type="number"
            className="input-box mono"
            style={{ width: 58, height: 24, fontSize: 11 }}
            value={seed}
            onChange={(e) => setSeed(Number(e.target.value) || 0)}
          />
          <button className="btn" style={{ height: 24, fontSize: 11 }} onClick={onResetDefault}>
            <RotateCcw size={11} /> {t("resetDefault")}
          </button>
        </div>
      </div>

      {/* Presets */}
      {sim.metadata.presets.length > 0 && (
        <div style={{ display: "flex", flexWrap: "wrap", gap: 5 }}>
          {sim.metadata.presets.map((p) => (
            <button
              key={p.id}
              className={`btn ${(sim.preset_id || sim.metadata.presets[0].id) === p.id ? "btn-primary" : ""}`}
              style={{ height: 24, fontSize: 11, padding: "0 8px" }}
              title={p.description_zh}
              onClick={() => onSelectPreset(p.id)}
            >
              {p.name_zh}
            </button>
          ))}
        </div>
      )}

      {/* General validation errors */}
      {!sim.valid && sim.errors.length > 0 && (
        <div className="error-banner">
          {sim.errors.map((e, i) => (
            <div key={i} style={{ marginBottom: i < sim.errors.length - 1 ? 4 : 0 }}>
              <strong>[{e.field}]</strong> {e.message_zh}
              {e.suggestion_zh && <div style={{ fontSize: 11, opacity: 0.9 }}>{t("suggestionPrefix")}{e.suggestion_zh}</div>}
            </div>
          ))}
        </div>
      )}

      {localError && <div className="error-banner">{localError}</div>}

      {/* Opset + Attributes */}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(150px, 1fr))", gap: 8 }}>
        <div>
          <label style={{ fontSize: 11, color: "var(--text-secondary)", display: "block", marginBottom: 2 }}>
            {t("opsetVersion")}
          </label>
          <input
            type="number"
            className="input-box mono"
            style={{ height: 26 }}
            min={sim.metadata.min_opset}
            max={28}
            value={draftOpset}
            onChange={(e) => {
              const v = Number(e.target.value) || sim.metadata.default_opset;
              setDraftOpset(v);
              runSim(draftInputs, draftAttrs, v);
            }}
          />
        </div>

        {sim.metadata.attr_schemas.map((a) => {
          const val = draftAttrs[a.name] ?? a.default;
          const attrErrs = errorsFor(`attrs.${a.name}`);
          return (
            <div key={a.name}>
              <label
                style={{ fontSize: 11, color: "var(--text-secondary)", display: "block", marginBottom: 2 }}
                title={a.description_zh}
              >
                {a.name}
              </label>
              {a.options ? (
                <select
                  className="select-box mono"
                  style={{ width: "100%", height: 26 }}
                  value={String(val)}
                  onChange={(e) => handleAttrChange(a.name, e.target.value, a.type)}
                >
                  {a.options.map((opt) => (
                    <option key={String(opt)} value={String(opt)}>{String(opt)}</option>
                  ))}
                </select>
              ) : a.type === "int" || a.type === "float" ? (
                <input
                  type="number"
                  step={a.type === "float" ? "any" : 1}
                  className="input-box mono"
                  style={{ height: 26 }}
                  value={Number(val)}
                  onChange={(e) => handleAttrChange(a.name, e.target.value, a.type)}
                />
              ) : (
                <input
                  className="input-box mono"
                  style={{ height: 26 }}
                  defaultValue={Array.isArray(val) ? val.join(", ") : String(val ?? "")}
                  key={`${a.name}_${JSON.stringify(val)}`}
                  onBlur={(e) => handleAttrChange(a.name, e.target.value, a.type)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") handleAttrChange(a.name, (e.target as HTMLInputElement).value, a.type);
                  }}
                />
              )}
              {attrErrs.map((er, idx) => (
                <div key={idx} style={{ fontSize: 10.5, color: "var(--danger)", marginTop: 2 }}>{er.message_zh}</div>
              ))}
            </div>
          );
        })}

        {sim.metadata.supports_bias && (
          <div style={{ display: "flex", alignItems: "flex-end" }}>
            <button className="btn" style={{ height: 26, width: "100%", justifyContent: "center" }} onClick={handleToggleBias}>
              {draftInputs.length >= 3 ? t("removeBias") : t("addBias")}
            </button>
          </div>
        )}
      </div>

      {/* Inputs Editor */}
      {draftInputs.map((td, idx) => {
        const tensorErrs = errorsFor(`inputs.${td.name}`);
        const isReshapeTarget = sim.op_type === "Reshape" && td.name === "shape";
        return (
          <div key={td.name} className="card-subtle" style={{ display: "flex", flexDirection: "column", gap: 6 }}>
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 6 }}>
              <span className="mono" style={{ fontWeight: 700, fontSize: 12 }}>
                {t("inputPrefix", { name: td.name })} <span style={{ fontWeight: 400, color: "var(--text-muted)" }}>({td.role})</span>
              </span>
              <div style={{ display: "flex", gap: 4, alignItems: "center" }}>
                <select
                  className="select-box mono"
                  style={{ height: 23, fontSize: 11 }}
                  value={td.dtype}
                  disabled={isReshapeTarget}
                  onChange={(e) => {
                    const nextInputs = draftInputs.map((it, i) => (i === idx ? { ...it, dtype: e.target.value } : it));
                    setDraftInputs(nextInputs);
                    runSim(nextInputs, draftAttrs);
                  }}
                >
                  {["FLOAT", "FLOAT16", "INT32", "INT64", "INT8", "UINT8", "BOOL"].map((dt) => (
                    <option key={dt} value={dt}>{dt}</option>
                  ))}
                </select>
                {!isReshapeTarget && (
                  <>
                    <button className="btn" style={{ height: 22, padding: "0 6px", fontSize: 10.5 }} onClick={() => handleFillTensor(idx, "sequential")}>{t("fillSeq")}</button>
                    <button className="btn" style={{ height: 22, padding: "0 6px", fontSize: 10.5 }} onClick={() => handleFillTensor(idx, "random_int")}>{t("fillRandInt")}</button>
                    <button className="btn" style={{ height: 22, padding: "0 6px", fontSize: 10.5 }} onClick={() => handleFillTensor(idx, "random_float")}>{t("fillRandFloat")}</button>
                    <button className="btn" style={{ height: 22, padding: "0 6px", fontSize: 10.5 }} onClick={() => handleFillTensor(idx, "zeros")}>{t("fillZeros")}</button>
                    <button className="btn" style={{ height: 22, padding: "0 6px", fontSize: 10.5 }} onClick={() => handleFillTensor(idx, "ones")}>{t("fillOnes")}</button>
                  </>
                )}
              </div>
            </div>

            <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
              {!isReshapeTarget && (
                <input
                  className="input-box mono"
                  style={{ width: 130, height: 26, fontSize: 11.5 }}
                  placeholder={t("shapePlaceholder")}
                  value={shapeTexts[td.name] ?? ""}
                  onChange={(e) => setShapeTexts({ ...shapeTexts, [td.name]: e.target.value })}
                  title={t("shapeEditTitle")}
                />
              )}
              <input
                className="input-box mono"
                style={{ flex: 1, height: 26, fontSize: 11.5 }}
                placeholder={isReshapeTarget ? t("reshapeTargetPlaceholder") : t("tensorValuesPlaceholder")}
                value={valueTexts[td.name] ?? ""}
                onChange={(e) => setValueTexts({ ...valueTexts, [td.name]: e.target.value })}
                onKeyDown={(e) => {
                  if (e.key === "Enter") handleApplyTensorEdits(idx);
                }}
              />
              <button className="btn btn-primary" style={{ height: 26, fontSize: 11 }} onClick={() => handleApplyTensorEdits(idx)}>
                {t("apply")}
              </button>
            </div>

            {tensorErrs.map((er, i) => (
              <div key={i} style={{ fontSize: 11, color: "var(--danger)" }}>
                {er.message_zh} {er.suggestion_zh || ""}
              </div>
            ))}
          </div>
        );
      })}
    </div>
  );
};
