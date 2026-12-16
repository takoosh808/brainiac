"""Precompute the result shards (S4, B-7 subset for the preview, P-2): run every grid point of a preset, write one shard per severity.

    spike/.venv/Scripts/python pipeline/precompute.py [--out precomputed] [--preset als]

One seed for every point of a preset (doc 05: paired no-stimulation and TMS points must share it). Each point is cached by
run_key, so a rerun with no change recomputes nothing. Not in the preview: FC (optional), prewritten explanations.
shortcut: imports the model builder and cache helpers from spike/sim.py; move them into the engine when B-7 is finished properly.
"""
import argparse
import hashlib
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from brainiac_engine import measures, presets, stimulation
from brainiac_engine.presets import RUN_MS, SKIP_MS
from brainiac_engine.regions import REGIONS, indices

SEED = 0
ROOT = Path(__file__).resolve().parents[1]
JOB_GB = 0.6  # measured 2026-12-15: peak 0.48 GB for one TMS job (peak_wset), plus margin. 0.3 ran out of memory on a 3.8 GB-free machine.


def _fmt(x: float) -> str:
    return f"{x:g}"


def grid(p: dict) -> list[dict]:
    """Every grid point of a preset in axis order, with its id (doc 05 section 2). Target is omitted when stim is none."""
    sev, stim, target = p["axes"]
    out = []
    for step, s in enumerate(sev["values"]):
        for st in stim["values"]:
            for tg in ([None] if st == "none" else target["values"]):
                settings = {"sev": s, "stim": st} | ({} if tg is None else {"target": tg})
                pid = f"{p['id']}/sev={_fmt(s)}/stim={st}" + ("" if tg is None else f"/target={tg}")
                out.append({"id": pid, "step": step, "settings": settings})
    return out


def _r(a, digits):
    return np.round(np.asarray(a, dtype=float), digits).tolist()


def build_point(rate: np.ndarray, p: dict, baseline: dict, settings: dict, seed: int) -> dict:
    """rate: the full, untrimmed output (N, steps). Returns the doc 05 Result."""
    dt = baseline["params"]["dt"]
    after = rate[:, int(round(SKIP_MS / dt)):]
    targets = indices(p["axes"][2]["values"])
    metrics = {
        "region_activity": _r(measures.region_activity(after), 4),
        "burst_rate_per_s": _r(measures.burst_rate_per_s(after, dt), 4),
        "global_sync": round(measures.global_sync(after, dt), 4),
    }
    if p.get("stimulation", {}).get("tms"):
        metrics["evoked_window_rate_hz"] = _r(stimulation.evoked_window_rate(rate, p, dt), 4)
    freqs, power = measures.psd(after[targets], dt)
    return {
        "settings": settings, "seed": seed, "metrics": metrics,
        "timeseries": {"regions": targets, "dt_ms": 5, "values": _r(measures.block_mean(after[targets], 5, dt), 3)},
        "psd": {"freqs_hz": _r(freqs, 1), "values": [[float(f"{v:.5g}") for v in row] for row in power]},
    }


def assemble(preset_id: str, points: dict, run_keys: list[str]) -> dict:
    return {
        "schema": "result-shard/1", "preset_id": preset_id,
        "results_hash": hashlib.sha256(json.dumps(sorted(run_keys)).encode()).hexdigest()[:12],
        "regions": list(REGIONS), "points": points,
        "explanations": {},  # preview: no prewritten explanations yet (doc 05 section 4)
    }


def _run(args):
    """One grid point: build the model, run it, return (grid id, run key, Result). Cached by run_key."""
    sys.path.insert(0, str(ROOT / "spike"))
    from neurolib.utils.loadData import Dataset
    from sim import EVO0, apply_keep, make_model, run_key
    doc = presets.load()
    p, baseline = presets.preset(doc, args["preset"]), doc["baseline"]
    g = args["point"]
    steps, ds = int(RUN_MS / baseline["params"]["dt"]), Dataset("hcp")
    keep = presets.model_change(p, g["step"], baseline).keep
    m = make_model(ds, apply_keep(ds.Cmat, keep), seed=SEED)
    m.params.update(EVO0, duration=RUN_MS)  # signalV must be set before startind is read
    r = stimulation.run_inputs(p, g["step"], g["settings"]["stim"], g["settings"].get("target"), baseline, m.getMaxDelay() + 1, steps)
    key = run_key(params=EVO0, exc=r.ext_exc_current, inh=r.ext_inh_current, keep=r.keep, seed=SEED, duration=RUN_MS,
                  tms=p.get("stimulation"), v="precompute-1")
    cache = Path(args["out"]) / "cache" / f"{key}.json"
    if cache.exists():
        return g["id"], key, json.loads(cache.read_text())
    m.params["ext_exc_current"], m.params["ext_inh_current"] = r.ext_exc_current, r.ext_inh_current
    m.run()  # never chunkwise: chunks would slice the input
    if not np.isfinite(m.output).all():
        raise RuntimeError(f"{g['id']}: non-finite rates; do not ship this point")
    point = build_point(m.output, p, baseline, g["settings"], SEED)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(point, separators=(",", ":")))
    return g["id"], key, point


def main(preset_id: str, out: Path) -> None:
    sys.path.insert(0, str(ROOT / "spike"))
    from sim import worker_count
    doc = presets.load()
    p = presets.preset(doc, preset_id)
    jobs = [{"preset": preset_id, "point": g, "out": str(out)} for g in grid(p)]
    with Pool(worker_count(JOB_GB, len(jobs))) as pool:
        done = pool.map(_run, jobs)
    by_id = {gid: (key, pt) for gid, key, pt in done}
    for step, s in enumerate(p["axes"][0]["values"]):
        ids = [g["id"] for g in grid(p) if g["step"] == step]
        shard = assemble(preset_id, {i: by_id[i][1] for i in ids}, [by_id[i][0] for i in ids])
        dest = out / preset_id / f"sev_{_fmt(s)}.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(shard, separators=(",", ":")))
        print(f"wrote {dest} ({dest.stat().st_size / 1024:.0f} KiB, {len(ids)} points)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "precomputed"))
    ap.add_argument("--preset", default="als")
    a = ap.parse_args()
    main(a.preset, Path(a.out))
