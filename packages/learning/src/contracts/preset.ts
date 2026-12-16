// Single source of truth for the shape of content/presets.yaml (doc 05 section 8).
// `npm run export-schemas` writes content/schemas/presets.schema.json, which Python validates against.
// Rules JSON Schema cannot express (region names exist, one step per severity value, ...) live in
// engine/brainiac_engine/presets.py and run on every load.
import { z } from "zod";

// One of the 80 names in content/regions.yaml (checked on load, not here).
const RegionName = z.string().min(1);

// ADR 0008: v0.1 ships none and TMS only. A new type adds its variant here and its branch in engine stimulation.py in one change.
const StimType = z.enum(["none", "tms"]);

const Citation = z.object({
  kind: z.enum(["primary", "supporting", "background", "preprint", "software"]),
  text: z.string().min(1),
  doi: z.string().optional(),
  url: z.string().optional(),
  note: z.string().optional(), // shown on the Citations page, e.g. what the paper is NOT cited for
}).strict();

// ADR 0007. Hyperexcitability: drive_regions get +k*mue_ext_mean excitatory and -k*mui_ext_mean inhibitory input.
// Degeneration: a connection W_ij is multiplied by keep_i * keep_j, keep_i = `keep` for regions in a weakened stage.
const AlsMechanism = z.object({
  kind: z.literal("als"),
  drive_regions: z.array(RegionName).min(1),
  keep: z.number().gt(0).lte(1),
  stages: z.array(z.object({ id: z.string().min(1), regions: z.array(RegionName).min(1) }).strict()).min(1),
  steps: z.array(z.object({
    drive_k: z.number().min(0),
    weakened_stages: z.array(z.string()),
  }).strict()).min(1),
}).strict();

// ADR 0008: one intermittent theta-burst train into the target region. Timings are checked against dt and the run on load (presets.py).
const TmsStimulation = z.object({
  kind: z.literal("itbs"),
  start_ms: z.number().min(0),
  bursts: z.number().int().positive(),
  burst_every_ms: z.number().positive(),
  pulses_per_burst: z.number().int().positive(),
  pulse_every_ms: z.number().positive(),
  pulse_width_ms: z.number().positive(),
  amplitude_x_mue: z.number().positive(), // a multiple of the baseline mue_ext_mean
  evoked_window_ms: z.number().positive(),
  simplifications: z.array(z.string().min(1)).min(1), // rule 1
  citations: z.array(Citation).min(1),
}).strict();

// One engine module per kind; add a kind here with its module.
const Mechanism = z.discriminatedUnion("kind", [AlsMechanism]);

export const Preset = z.object({
  id: z.string().regex(/^[a-z][a-z0-9_]*$/),
  name: z.string().min(1),
  description: z.string().min(1), // one plain sentence
  axes: z.tuple([
    z.object({ id: z.literal("sev"), values: z.array(z.number().min(0).max(1)).min(2) }).strict(),
    z.object({ id: z.literal("stim"), values: z.array(StimType).min(1) }).strict(),
    z.object({ id: z.literal("target"), values: z.array(RegionName).min(1) }).strict(),
  ]),
  mechanism: Mechanism,
  stimulation: z.object({ tms: TmsStimulation }).strict().optional(), // required when axes.stim has "tms" (checked on load)
  expected_signature: z.object({ text: z.string().min(1), test: z.string().min(1) }).strict(),
  caveat: z.string().min(1),
  simplifications: z.array(z.string().min(1)), // rule 1: labelled on the Citations page
  citations: z.array(Citation).min(1),
}).strict();

// ADR 0006: the healthy operating point every preset changes. The parameter names are listed strictly: neurolib
// accepts unknown names silently, so a typo would otherwise run the model with that parameter's default.
const Baseline = z.object({
  id: z.string().min(1),
  adr: z.string().min(1),
  source: z.string().min(1),
  params: z.object({
    mue_ext_mean: z.number(), mui_ext_mean: z.number(), b: z.number(), sigma_ou: z.number(),
    Ke_gl: z.number(), signalV: z.number(), dt: z.number(),
  }).strict(),
  caveats: z.array(z.string().min(1)).min(1), // ADR 0006 "Caveats for the Citations page"
  citations: z.array(Citation).min(1),
}).strict();

export const PresetsFile = z.object({
  schema: z.literal("presets/1"),
  baseline: Baseline,
  presets: z.array(Preset).min(1),
}).strict();

export type Preset = z.infer<typeof Preset>;
export type PresetsFile = z.infer<typeof PresetsFile>;
