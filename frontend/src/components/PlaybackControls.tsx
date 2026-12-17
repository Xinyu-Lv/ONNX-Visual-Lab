import React from "react";
import { Play, Pause, SkipBack, SkipForward, RotateCcw, Repeat } from "lucide-react";
import { useI18n } from "../i18n";
import { PLAYBACK_SPEEDS } from "../utils/playback";

interface PlaybackControlsProps {
  totalSteps: number;
  currentStep: number;
  playing: boolean;
  speed: number;
  loopEnabled: boolean;
  onTogglePlay: () => void;
  onToggleLoop: () => void;
  onPrev: () => void;
  onNext: () => void;
  onScrub: (idx: number) => void;
  onReplay: () => void;
  onChangeSpeed: (s: number) => void;
}

export const PlaybackControls: React.FC<PlaybackControlsProps> = ({
  totalSteps,
  currentStep,
  playing,
  speed,
  loopEnabled,
  onTogglePlay,
  onToggleLoop,
  onPrev,
  onNext,
  onScrub,
  onReplay,
  onChangeSpeed,
}) => {
  const { t } = useI18n();
  const disabled = totalSteps === 0;
  return (
    <div className="card-subtle" style={{ display: "flex", flexDirection: "column", gap: 6 }}>
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6, flexWrap: "wrap" }}>
        <div style={{ display: "flex", alignItems: "center", gap: 4 }}>
          <button className="btn btn-icon" onClick={onReplay} disabled={disabled} title={t("replayTip")} data-testid="replay-btn">
            <RotateCcw size={13} />
          </button>
          <button className="btn btn-icon" onClick={onPrev} disabled={disabled || currentStep <= 0} title={t("prevStepTip")} data-testid="prev-step-btn">
            <SkipBack size={13} />
          </button>
          <button
            className="btn btn-primary"
            onClick={onTogglePlay}
            disabled={disabled}
            style={{ height: 28, padding: "0 11px" }}
            title={t("playPauseTip")}
            data-testid="play-pause-btn"
          >
            {playing ? <Pause size={13} /> : <Play size={13} />}
            {playing ? t("pause") : currentStep >= totalSteps - 1 && totalSteps > 0 ? t("replay") : t("play")}
          </button>
          <button className="btn btn-icon" onClick={onNext} disabled={disabled || currentStep >= totalSteps - 1} title={t("nextStepTip")} data-testid="next-step-btn">
            <SkipForward size={13} />
          </button>
          <button
            className={`btn ${loopEnabled ? "btn-loop-active" : "btn-loop-inactive"}`}
            style={{ height: 28, padding: "0 8px", fontSize: 11.5 }}
            onClick={onToggleLoop}
            aria-pressed={loopEnabled}
            title={loopEnabled ? t("loopOnTip") : t("loopOffTip")}
            data-testid="loop-toggle-btn"
          >
            <Repeat size={13} />
            {t("loopLabel")}
          </button>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
          <span className="mono" style={{ fontSize: 11.5, color: "var(--text-secondary)" }}>
            {t("stepCounter", { cur: totalSteps > 0 ? currentStep + 1 : 0, total: totalSteps })}
          </span>
          <select
            data-testid="speed-select"
            className="select-box mono"
            style={{ height: 24, fontSize: 11 }}
            value={speed}
            onChange={(e) => onChangeSpeed(Number(e.target.value))}
            title={t("speedTip")}
          >
            {PLAYBACK_SPEEDS.map((s) => (
              <option key={s} value={s}>{s}×</option>
            ))}
          </select>
        </div>
      </div>

      <input
        type="range"
        min={0}
        max={Math.max(totalSteps - 1, 0)}
        value={Math.min(currentStep, Math.max(totalSteps - 1, 0))}
        disabled={disabled}
        onChange={(e) => onScrub(Number(e.target.value))}
        style={{ width: "100%", cursor: disabled ? "not-allowed" : "pointer" }}
      />
    </div>
  );
};
