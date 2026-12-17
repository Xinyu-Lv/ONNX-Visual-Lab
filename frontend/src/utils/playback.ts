/** Shared animation playback speed, loop preference, and timing helpers. */

export const PLAYBACK_SPEEDS = [0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 4] as const;

export const STORAGE_LOOP_KEY = "oxlab_loop";
export const STORAGE_SPEED_KEY = "oxlab_speed";
export const LOOP_END_DWELL_MS = 1000;

export function loadSavedLoop(): boolean {
  try {
    const saved = localStorage.getItem(STORAGE_LOOP_KEY);
    return saved === null ? true : saved === "true";
  } catch {
    return true;
  }
}

export function loadSavedSpeed(): number {
  try {
    const raw = localStorage.getItem(STORAGE_SPEED_KEY);
    if (!raw) return 1;
    const val = Number(raw);
    return (PLAYBACK_SPEEDS as readonly number[]).includes(val) ? val : 1;
  } catch {
    return 1;
  }
}

export function getStepIntervalMs(speed: number): number {
  return Math.max(120, Math.round(900 / Math.max(speed, 0.05)));
}

export function getAnimDurationMs(speed: number): number {
  return Math.min(2600, Math.max(90, Math.round(320 / Math.max(speed, 0.05))));
}

export function stepSpeedUp(current: number): number {
  const idx = PLAYBACK_SPEEDS.findIndex((s) => s >= current - 1e-6);
  if (idx < 0) return 1;
  return PLAYBACK_SPEEDS[Math.min(PLAYBACK_SPEEDS.length - 1, idx + 1)];
}

export function stepSpeedDown(current: number): number {
  let idx = PLAYBACK_SPEEDS.findIndex((s) => Math.abs(s - current) < 1e-6);
  if (idx < 0) idx = PLAYBACK_SPEEDS.findIndex((s) => s >= current);
  if (idx < 0) return 1;
  return PLAYBACK_SPEEDS[Math.max(0, idx - 1)];
}
