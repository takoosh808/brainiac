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
  metrics: { region_activity: number[]; evoked_window_rate_hz?: number[]; fc_summary?: FcSummary };
  timeseries: { regions: number[]; dt_ms: number; values: number[][] };
  psd: { freqs_hz: number[]; values: number[][] };
}
/** Power curves as [x, y] in 0..1: x is frequency up to maxHz, y is log power on the range shared by all curves, so they can be compared. */
export function spectrumPoints(freqs: number[], curves: number[][], maxHz: number): [number, number][][] {
  const n = freqs.filter((f) => f <= maxHz).length;
  const logs = curves.map((c) => c.slice(0, n).map((p) => Math.log10(Math.max(p, 1e-12))));
  const lo = Math.min(...logs.flat()), span = Math.max(...logs.flat()) - lo || 1;
  return logs.map((c) => c.map((v, i) => [freqs[i] / maxHz, (v - lo) / span]));
}

export interface FcSummary { mean: number; motor_network_mean?: number; motor_network_range?: [number, number] }

export interface Shard { regions: string[]; points: Record<string, Point> }

export const pointId = (sev: number, stim: Stim, side: Side) =>
  stim === "none" ? `als/sev=${sev}/stim=none` : `als/sev=${sev}/stim=tms/target=Precentral_${side}`;

export const severities = (p: PresetLite): number[] => p.axes.find((a) => a.id === "sev")!.values as number[];
export const targetName = (side: Side) => `Precentral_${side}`;

/** Which precomputed pulse result a probe position has. Only the two motor areas have been simulated (ADR 0008). */
export const probeSide = (region: string | null): Side | null => (region === "Precentral_L" ? "L" : region === "Precentral_R" ? "R" : null);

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

/** One cell of content/probe/als.json. The status is decided in pipeline/probe.py (ADR 0011); the page only words it. */
export type ProbeCell = { status: "responds"; d: number } | { status: "no_reliable_response" | "unstable" };
export function probeText(c: ProbeCell, preset: PresetLite, step: number): string[] {
  const now = preset.mechanism.steps[step];
  const als = now.weakened_stages.length ? " At this setting, ALS in the model reaches this area only through overactive motor areas and weakened connections."
    : now.drive_k > 0 ? " At this setting the model changes only the motor areas, so ALS can reach this area only through its connections to them." : "";
  if (!("d" in c)) return [c.status === "unstable" ? "Magnetic pulses: the model did not behave reliably with pulses here, so we show no result." : "Magnetic pulses: the model showed no reliable response here."];
  return [
    `Magnetic pulses: they are going into this area. In the model, its activity rose by ${c.d.toFixed(1)} times a second during and just after each burst.`,
    "In the model, every brain area is built from the same simulated neurons, and the pulse adds current straight into this area. So its activity goes up almost anywhere you place the probe. Differences between areas come only from their connections. The pulse strength was chosen for the motor area and reused here unchanged. None of this has been checked against experiments on people.",
    `Changes as you move the severity slider were not tested and may be noise.${als}`,
  ];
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

/** What the model does to one area at the current settings. Says only what the preset and the computed numbers support. */
export function regionEffect(a: { preset: PresetLite; region: string; step: number; stim: Stim; side: Side; healthy: number; als: number; pulse: number }): string[] {
  const f = (x: number) => x.toFixed(1), out: string[] = [], m = a.preset.mechanism, now = m.steps[a.step];
  const stage = m.stages.find((g) => g.regions.includes(a.region));
  const driven = now.drive_k > 0 && m.drive_regions.includes(a.region);
  if (a.step === 0) out.push("ALS: nothing is changed here. This is the healthy baseline.");
  else {
    // drive_k is 0.5 or 1 (asserted in scripts/prepare-data.mjs); at 1 the background calming input is gone entirely (ADR 0007)
    if (driven) out.push(`ALS: the model ${now.drive_k < 1 ? "adds half again to this area's background excitatory input and removes half" : "doubles this area's background excitatory input and removes all"} of its background calming input, to copy the overactivity reported in ALS.`);
    if (driven && activityClaimShown(a.preset, a.step)) out.push(`In the model it fires ${f(a.als)} times a second, against ${f(a.healthy)} when healthy.`);
    // shortcut: "halves" is mechanism.keep = 0.5, asserted in scripts/prepare-data.mjs; derive the word if a preset uses another value
    if (stage && now.weakened_stages.includes(stage.id)) out.push("ALS: at this setting the model halves the strength of this area's connections. A connection to another weakened area keeps a quarter of its strength.");
    else if (stage) {
      const from = m.steps.findIndex((s) => s.weakened_stages.includes(stage.id));
      out.push(now.weakened_stages.length
        ? `ALS: at this setting this area's connections to the lit areas are already halved. The model weakens the rest of its connections from severity setting ${from}.`
        : `ALS: the model weakens this area's connections from severity setting ${from}. It has not done that at this setting.`);
    }
    else if (!driven) out.push(`ALS: ${now.weakened_stages.length ? "the model does not target this area. Its connections to the lit areas are halved at this setting." : "the model does not change this area at this setting."} This does not mean ALS leaves it alone in people.`);
    if (!(driven && activityClaimShown(a.preset, a.step))) out.push("We make no claim about how this area's activity changes at this setting.");
  }
  if (a.stim === "tms") {
    const side = a.side === "L" ? "left" : "right";
    if (a.region !== targetName(a.side)) out.push(`Magnetic pulses: they go into the ${side} motor area only. We make no claim about what they do here.`);
    else {
      out.push(`Magnetic pulses: they are going into this area. In the model, its activity rose by ${f(a.pulse)} times a second during and just after each burst.`);
      if (a.step > 0) out.push("In ALS the size of that response comes from the model's settings and does not confirm what happens in patients.");
    }
  }
  return out;
}
