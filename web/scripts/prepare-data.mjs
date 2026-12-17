// Copies the generated model output and atlas into public/data, and turns presets.yaml into JSON.
// The site reads only these files. Run `python pipeline/precompute.py` first.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import yaml from "js-yaml";
import { buildInfo } from "./region-info.mjs";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..", "..");
const out = path.join(root, "web", "public", "data");
fs.rmSync(out, { recursive: true, force: true });
fs.mkdirSync(path.join(out, "als"), { recursive: true });
fs.mkdirSync(path.join(out, "atlas"), { recursive: true });

const shards = fs.readdirSync(path.join(root, "precomputed", "als")).filter((f) => /^sev_.*\.json$/.test(f));
if (shards.length !== 6) throw new Error(`expected 6 shards in precomputed/als, found ${shards.length}. Run pipeline/precompute.py`);
for (const f of shards) fs.copyFileSync(path.join(root, "precomputed", "als", f), path.join(out, "als", f));
for (const f of ["aal2_meshes.json", "aal2_meshes.bin"]) fs.copyFileSync(path.join(root, "content", "atlas", f), path.join(out, "atlas", f));
const presets = yaml.load(fs.readFileSync(path.join(root, "content", "presets.yaml"), "utf8"));
fs.writeFileSync(path.join(out, "presets.json"), JSON.stringify(presets));
if (presets.presets.find((x) => x.id === "als").mechanism.keep !== 0.5) throw new Error('mechanism.keep is not 0.5: regionEffect in src/model.ts says "halves"');
const mech = presets.presets.find((x) => x.id === "als").mechanism;
if (!mech.steps.every((s) => [0, 0.5, 1].includes(s.drive_k))) throw new Error("drive_k is not 0, 0.5 or 1: regionEffect in src/model.ts words it as half or all");
// regionEffect shows each motor area's own activity as a rise, so each must really rise where the claim is shown
const shard = (i) => JSON.parse(fs.readFileSync(path.join(root, "precomputed", "als", `sev_${presets.presets.find((x) => x.id === "als").axes[0].values[i]}.json`), "utf8"));
const rate = (i, r) => { const s = shard(i); return Object.entries(s.points).find(([k]) => k.endsWith("stim=none"))[1].metrics.region_activity[s.regions.indexOf(r)]; };
mech.steps.forEach((s, i) => { if (s.drive_k > 0 && !s.weakened_stages.length) for (const r of mech.drive_regions) if (!(rate(i, r) > rate(0, r))) throw new Error(`${r} does not rise at step ${i}, but the site says it does`); });
const info = yaml.load(fs.readFileSync(path.join(root, "content", "region_info.yaml"), "utf8"));
const { regions } = yaml.load(fs.readFileSync(path.join(root, "content", "regions.yaml"), "utf8"));
const read = (f) => (fs.existsSync(f) ? yaml.load(fs.readFileSync(f, "utf8"), { schema: yaml.JSON_SCHEMA }) : null);
const srcDir = path.join(root, "content", "sources"), sources = {};
for (const f of fs.existsSync(srcDir) ? fs.readdirSync(srcDir).filter((f) => f.endsWith(".yaml")) : []) sources[f.slice(0, -5)] = read(path.join(srcDir, f));
fs.writeFileSync(path.join(out, "region_info.json"), JSON.stringify(buildInfo(info, read(path.join(root, "content", "region_claims.yaml")) ?? {}, sources, regions)));
// Optional: the site works without it and says the area is not simulated yet (ADR 0011).
const probe = path.join(root, "content", "probe", "als.json");
if (fs.existsSync(probe)) fs.copyFileSync(probe, path.join(out, "probe.json"));
console.log(`prepared ${shards.length} shards, atlas, presets.json -> web/public/data`);
