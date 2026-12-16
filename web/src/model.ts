// Pure rules for what the page shows. No React, no DOM. Numbers come from the result shards, text rules from here.
export type Stim = "none" | "tms";
export type Side = "L" | "R";

export interface Stage { id: string; regions: string[] }
export interface Step { drive_k: number; weakened_stages: string[] }
export interface PresetLite {
  axes: { id: string; values: (number | string)[] }[];
  mechanism: { drive_regions: string[]; stages: Stage[]; steps: Step[] };
}
export interface Point {
  metrics: { region_activity: number[]; evoked_window_rate_hz?: number[] };
  timeseries: { regions: number[]; dt_ms: number; values: number[][] };
}
export interface Shard { regions: string[]; points: Record<string, Point> }

export const pointId = (sev: number, stim: Stim, side: Side) =>
  stim === "none" ? `als/sev=${sev}/stim=none` : `als/sev=${sev}/stim=tms/target=Precentral_${side}`;

export const severities = (p: PresetLite): number[] => p.axes.find((a) => a.id === "sev")!.values as number[];
export const targetName = (side: Side) => `Precentral_${side}`;

export interface Lit { drive: { regions: string[]; level: number } | null; stages: Stage[] }

/** Which groups are drawn bright at this step. The motor areas show as more active only where the
 *  expected signature claims it (no weakened groups); once connections weaken, the groups show instead. */
export function litGroups(p: PresetLite, step: number): Lit {
  const s = p.mechanism.steps[step];
  const stages = p.mechanism.stages.filter((g) => s.weakened_stages.includes(g.id));
  const maxK = Math.max(...p.mechanism.steps.map((x) => x.drive_k));
  const drive = s.drive_k > 0 && stages.length === 0 ? { regions: p.mechanism.drive_regions, level: s.drive_k < maxK ? 0.6 : 1 } : null;
  return { drive, stages };
}

/** ADR 0008/0009: the activity comparison is claimed only at steps that have drive and no weakened groups. */
export const activityClaimShown = (p: PresetLite, step: number) => litGroups(p, step).drive !== null;

export function summary(a: { preset: PresetLite; step: number; stim: Stim; side: Side; healthy: number; als: number; pulse: number }): string[] {
  const f = (x: number) => x.toFixed(1), area = a.side === "L" ? "left" : "right", out: string[] = [];
  if (a.step === 0) out.push("This is the healthy baseline: the brain model before any ALS change. Move the severity setting to add the changes.");
  else if (activityClaimShown(a.preset, a.step))
    out.push(`In the model, the motor areas are more active than in a healthy brain: ${f(a.als)} against ${f(a.healthy)} times per second in the ${area} one. The model gives these areas extra excitement and less calming input, which is the change reported in ALS.`);
  else {
    const n = litGroups(a.preset, a.step).stages.length;
    out.push(`At this step the model halves the connections of ${n === 1 ? "group 1" : n === 2 ? "groups 1 and 2" : "groups 1, 2 and 3"} of brain areas, lit on the brain. The groups follow where abnormal protein is found in brain tissue after death.`);
    out.push("The model makes no claim about activity changes at this setting.");
  }
  if (a.stim === "tms") {
    out.push(a.step === 0
      ? `Magnetic pulses raised the ${area} motor area by ${f(a.pulse)} per second in the instant after each burst.`
      : `Magnetic pulses raised the ${area} motor area by ${f(a.pulse)} per second in the instant after each burst. In ALS the size of that response comes from the model's settings and does not confirm what happens in patients.`);
  }
  return out;
}

/** Mean of consecutive blocks of n samples; a short tail is dropped. */
export function blockMean(v: number[], n: number): number[] {
  const out: number[] = [];
  for (let i = 0; i + n <= v.length; i += n) { let s = 0; for (let j = i; j < i + n; j++) s += v[j]; out.push(s / n); }
  return out;
}

/** Shards drop the first 2 s of each 10 s run (RUN_MS/SKIP_MS in engine/brainiac_engine/presets.py). */
export const SKIP_MS = 2000;
/** Start and end of the pulse train in seconds on the shard's time axis. */
export const pulseWindowSec = (t: { start_ms: number; bursts: number; burst_every_ms: number }): [number, number] =>
  [(t.start_ms - SKIP_MS) / 1000, (t.start_ms + t.bursts * t.burst_every_ms - SKIP_MS) / 1000];
