"""Magnetic probe results for every area and severity step, by the pre-registered test in docs/decisions/0011.

    spike/.venv/Scripts/python pipeline/probe.py --limit 100   # time the first runs, write nothing
    spike/.venv/Scripts/python pipeline/probe.py               # the full run; resumable; writes content/probe/als.json
"""
import argparse
import functools
import hashlib
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path
from typing import NamedTuple
import numpy as np
from brainiac_engine import presets, stimulation
from brainiac_engine.presets import RUN_MS
from brainiac_engine.regions import REGIONS, indices

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "precomputed" / "cache-probe"
OUT = ROOT / "content" / "probe" / "als.json"
JOB_GB = 0.6  # measured for one TMS job: peak 0.48 GB (see precompute.py)
FLOOR = 0.07  # Hz, rate noise floor
AFTER_MS = 8000
STAGE1, STAGE2 = range(0, 5), range(5, 10)
CONTROL = {"Precentral_L": (3.15, 0.66), "Precentral_R": (3.11, 0.25)}  # ADR 0008 step 0: mean d, SE


class Trial(NamedTuple):
    """One seed of one cell, paired with the no-pulse run at the same step and seed."""
    d: float          # E_tms - E_none at the target, Hz
    after: float      # after_tms - after_none at the target, Hz
    after_all: float  # the same for the mean over all 80 regions, Hz
    ok: bool          # finite, and bitwise equal to the no-pulse run before the first pulse


def _mean_se(x) -> tuple[float, float]:
    a = np.asarray(x, dtype=float)
    return float(a.mean()), float(a.std(ddof=1) / np.sqrt(len(a)))


def _stage(trials: list[Trial]) -> str:
    if not all(t.ok and np.isfinite([t.d, t.after, t.after_all]).all() for t in trials):
        return "unstable"
    for field in ("after", "after_all"):
        m, se = _mean_se([getattr(t, field) for t in trials])
        if not abs(m) < max(3 * se, FLOOR):
            return "unstable"
    m, se = _mean_se([t.d for t in trials])
    return "pass" if m > 3 * se and m >= FLOOR else "no_reliable_response"


def classify(stage1: list[Trial], stage2: list[Trial] | None) -> dict:
    first = _stage(stage1)
    if first != "pass":
        return {"status": first}
    if stage2 is None:
        raise ValueError("stage 1 passed: it must be confirmed on fresh seeds before it has a status")
    second = _stage(stage2)
    if second != "pass":
        return {"status": second}
    return {"status": "responds", "d": round(float(np.mean([t.d for t in stage1 + stage2])), 1)}


def inputs_hash(doc: dict) -> str:
    p = presets.preset(doc, "als")
    tms = {k: v for k, v in p["stimulation"]["tms"].items() if k not in ("citations", "simplifications")}
    used = {"params": doc["baseline"]["params"], "mechanism": p["mechanism"], "tms": tms}
    return hashlib.sha256(json.dumps(used, sort_keys=True).encode()).hexdigest()[:12]


@functools.cache
def _setup():
    """Read once per worker: validating presets and loading the dataset cost about 10% of a run."""
    from neurolib.utils.loadData import Dataset
    return presets.load(), Dataset("hcp")


def _run(job):
    """(seed, step, target or None) -> per-run scalars. Cached by run_key."""
    seed, step, target = job
    sys.path.insert(0, str(ROOT / "spike"))
    from sim import EVO0, apply_keep, make_model, run_key
    doc, ds = _setup()
    p, base = presets.preset(doc, "als"), doc["baseline"]
    dt = base["params"]["dt"]
    steps = int(RUN_MS / dt)
    c = presets.model_change(p, step, base)
    m = make_model(ds, apply_keep(ds.Cmat, c.keep), seed=seed)
    m.params.update(EVO0, duration=RUN_MS)  # signalV must be set before startind is read
    r = c if target is None else stimulation.probe_inputs(p, step, target, base, m.getMaxDelay() + 1, steps)
    key = run_key(params=EVO0, exc=r.ext_exc_current, inh=r.ext_inh_current, keep=r.keep, seed=seed,
                  duration=RUN_MS, tms=inputs_hash(doc), target=target, v="probe-1")
    path = CACHE / f"{key}.json"
    if path.exists():
        return job, json.loads(path.read_text())
    m.params["ext_exc_current"], m.params["ext_inh_current"] = r.ext_exc_current, r.ext_inh_current
    m.run()  # never chunkwise: chunks would slice the input
    out = m.output
    before = out[:, : int(round(p["stimulation"]["tms"]["start_ms"] / dt)) - 1]
    e, after = stimulation.evoked_window_rate(out, p, dt), out[:, int(AFTER_MS / dt):].mean(axis=1)
    res = {"finite": bool(np.isfinite(out).all()), "before": hashlib.sha256(np.ascontiguousarray(before).tobytes()).hexdigest()[:16],
           "after_all": float(after.mean())}
    if target is None:
        res |= {"e": e.tolist(), "after": after.tolist()}
    else:
        t = indices([target])[0]
        res |= {"e": float(e[t]), "after": float(after[t])}
    tmp = path.with_suffix(".tmp")  # a run killed mid-write must not leave a file that resume would trust
    tmp.write_text(json.dumps(res))
    tmp.replace(path)
    return job, res


def _trial(runs, seed, step, target) -> Trial:
    a, b, t = runs[(seed, step, target)], runs[(seed, step, None)], indices([target])[0]
    return Trial(a["e"] - b["e"][t], a["after"] - b["after"][t], a["after_all"] - b["after_all"],
                 a["finite"] and b["finite"] and a["before"] == b["before"])


def _do(pool, runs, jobs, label):
    jobs = [j for j in jobs if j not in runs]
    t0 = time.perf_counter()
    for n, (job, res) in enumerate(pool.imap_unordered(_run, jobs), 1):
        runs[job] = res
        if n % 100 == 0 or n == len(jobs):
            took = time.perf_counter() - t0
            print(f"{label}: {n}/{len(jobs)} runs, {took / 60:.1f} min, about {took / n * (len(jobs) - n) / 60:.0f} min left", flush=True)


def main(limit: int | None) -> None:
    sys.path.insert(0, str(ROOT / "spike"))
    from sim import worker_count
    doc = presets.load()
    levels = range(len(presets.preset(doc, "als")["mechanism"]["steps"]))
    CACHE.mkdir(parents=True, exist_ok=True)
    workers = worker_count(JOB_GB, 10_000)
    print(f"{workers} workers", flush=True)
    runs: dict = {}
    with Pool(workers) as pool:
        # control first: if the motor areas do not reproduce ADR 0008, nothing else is worth running
        _do(pool, runs, [(s, 0, t) for s in range(10) for t in [None, *CONTROL]], "control")
        for t, (ref, ref_se) in CONTROL.items():
            first = [_trial(runs, s, 0, t) for s in STAGE1]
            cell = classify(first, [_trial(runs, s, 0, t) for s in STAGE2])
            mean, _ = _mean_se([x.d for x in first])
            print(f"control {t}: {cell}, stage 1 mean d {mean:+.2f} (ADR 0008: {ref:+.2f}, SE {ref_se})", flush=True)
            if cell["status"] != "responds" or abs(mean - ref) > 3 * ref_se:
                raise SystemExit(f"CONTROL FAILED at {t}. Nothing is published (ADR 0011).")
        _do(pool, runs, [(s, k, None) for s in range(10) for k in levels], "no-pulse")
        one = [(s, k, t) for k in levels for t in REGIONS for s in STAGE1]
        if limit:
            _do(pool, runs, [j for j in one if j not in runs][:limit], "timing")
            return
        _do(pool, runs, one, "stage 1")
        first = {(k, t): [_trial(runs, s, k, t) for s in STAGE1] for k in levels for t in REGIONS}
        passed = [c for c, tr in first.items() if _stage(tr) == "pass"]
        print(f"stage 1: {len(passed)} of {len(first)} cells pass; confirming them on fresh seeds", flush=True)
        _do(pool, runs, [(s, k, t) for k, t in passed for s in STAGE2], "stage 2")
    steps, counts = [{} for _ in levels], {}
    for (k, t), tr in first.items():
        cell = classify(tr, [_trial(runs, s, k, t) for s in STAGE2] if (k, t) in passed else None)
        steps[k][t] = cell
        counts[cell["status"]] = counts.get(cell["status"], 0) + 1
        if cell["status"] != "responds":
            base_rate = np.mean([runs[(s, k, None)]["after"][indices([t])[0]] for s in STAGE1])
            print(f"  step {k} {t}: {cell['status']}  (no-pulse rate {base_rate:.2f} Hz; mean d {np.mean([x.d for x in tr]):+.2f})")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"schema": "probe/1", "inputs_hash": inputs_hash(doc), "steps": steps}, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {OUT}: {counts}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    main(ap.parse_args().limit)
