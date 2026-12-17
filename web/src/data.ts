import type { PresetLite, Shard } from "./model";
import { severities, type ProbeCell } from "./model";

export interface Citation { kind: string; text: string; doi?: string; note?: string }
export interface PresetFull extends PresetLite {
  id: string; name: string; description: string; caveat: string; simplifications: string[]; citations: Citation[];
  expected_signature: { text: string };
  stimulation?: { tms: { start_ms: number; bursts: number; burst_every_ms: number; simplifications: string[]; citations: Citation[] } };
}
export interface PresetsFile { baseline: { citations?: Citation[]; simplifications?: string[] }; presets: PresetFull[] }
export interface AtlasRegion { name: string; centroid_mm: number[]; v_offset: number; n_verts: number; f_offset: number; n_faces: number }
export interface AreaSource { url: string; title: string; authors: string; year: string; license: string; doi?: string }
export interface AreaInfo { name: string; unsourced: boolean; claims: { text: string; side: "both" | "L" | "R"; source: AreaSource }[]; legacy?: { does: string; source: string } }
export type RegionInfo = Record<string, AreaInfo>;
export interface Atlas { regions: AtlasRegion[]; buf: ArrayBuffer }

const json = async <T,>(url: string): Promise<T> => {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r.json() as Promise<T>;
};

/** The core app needs only presets and the six shards (about 0.4 MB). Fetched in parallel. */
export type ProbeTable = { steps: Record<string, ProbeCell>[] };
export const loadProbe = () => json<ProbeTable>("data/probe.json");

export async function loadCore(): Promise<{ preset: PresetFull; presets: PresetsFile; shards: Shard[]; info: RegionInfo }> {
  const [presets, info] = await Promise.all([json<PresetsFile>("data/presets.json"), json<RegionInfo>("data/region_info.json")]);
  const preset = presets.presets.find((p) => p.id === "als")!;
  const names = severities(preset).map((s) => `data/als/sev_${s}.json`);
  const shards = await Promise.all(names.map((u) => json<Shard>(u)));
  return { preset, presets, shards, info };
}

/** The 3D shapes are loaded separately so the text and numbers never wait on them. */
export async function loadAtlas(): Promise<Atlas> {
  const [meta, bin] = await Promise.all([
    json<{ regions: AtlasRegion[] }>("data/atlas/aal2_meshes.json"),
    fetch("data/atlas/aal2_meshes.bin").then((r) => { if (!r.ok) throw new Error("atlas bin"); return r.arrayBuffer(); }),
  ]);
  return { regions: meta.regions, buf: bin };
}
