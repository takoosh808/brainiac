// Copies the generated model output and atlas into public/data, and turns presets.yaml into JSON.
// The site reads only these files. Run `python pipeline/precompute.py` first.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import yaml from "js-yaml";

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
console.log(`prepared ${shards.length} shards, atlas, presets.json -> web/public/data`);
