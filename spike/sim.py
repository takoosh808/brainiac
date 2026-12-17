"""Spike's single place that builds and runs a model, so every run is set up the same way."""
import hashlib
import json
import os
from importlib.metadata import version
import numpy as np
import psutil
from neurolib.models.aln import ALNModel

import fastaln
from brainiac_engine import presets as _presets
from brainiac_engine.regions import indices

fastaln.install()  # same numbers, less time; tests/test_fastaln.py proves it

# Single source: content/presets.yaml (CLAUDE.md rule 3; eng review D2). Baseline evo0 = ADR 0006, ALS = ADR 0007.
_DOC = _presets.load()
EVO0 = dict(_DOC["baseline"]["params"])
PRECENTRAL = indices(["Precentral_L", "Precentral_R"])


def make_model(ds, cmat=None, seed=0):
    # The seed must go to the constructor: it draws the random initial conditions there.
    # Setting params["seed"] later only seeds integration noise (NFR-SCI-4).
    return ALNModel(Cmat=ds.Cmat if cmat is None else cmat, Dmat=ds.Dmat, seed=seed)


def run_bold(m):
    # chunkwise bounds memory: a whole-run allocation ran out of memory (bold_hcp.log, 1.79 GiB array).
    m.run(chunkwise=True, bold=True)


# Library versions are part of every cache key: an upgrade must rerun, not reuse (sprint 1 audit). Pinned in requirements.txt.
LIBS = {m: version(m) for m in ("neurolib", "numpy", "numba", "scipy")}


def run_key(**inputs):
    """12-hex hash of everything handed to one run (params, input arrays, keep factors, durations, seed, libraries).
    Cached results are named by it, so a change in content, run settings, engine formulas or libraries never reuses
    old files."""
    # Small arrays keep their old list encoding, so B-1/B-2 cache names do not change. A TMS input is (80, ~50k): hash its bytes
    # instead of building ~4M Python floats (ADR 0008, advisor 2026-12-15).
    enc = lambda o: (o.tolist() if o.size <= 10_000 else
                     {"sha256": hashlib.sha256(np.ascontiguousarray(o).tobytes()).hexdigest(), "shape": o.shape, "dtype": str(o.dtype)}
                     ) if isinstance(o, np.ndarray) else repr(o)
    return hashlib.sha256(json.dumps({**inputs, "libs": LIBS}, sort_keys=True, default=enc).encode()).hexdigest()[:12]


def save_atomic(path, arr):
    # A run killed mid-write must not leave a file that resume would trust.
    tmp = path + ".tmp"  # must not end in .npy, or fc_*.npy globs pick up half-written files
    with open(tmp, "wb") as f:
        np.save(f, arr)
    os.replace(tmp, path)


def peak_gb():
    mi = psutil.Process().memory_info()
    return getattr(mi, "peak_wset", mi.rss) / 2**30  # peak_wset is Windows-only


def worker_count(job_gb, jobs):
    free_gb = psutil.virtual_memory().available / 2**30
    return max(1, min(jobs, os.cpu_count() or 1, int(free_gb * 0.8 // job_gb)))


ALS = _presets.preset(_DOC, "als")
ALS_STAGES = {s["id"]: indices(s["regions"]) for s in ALS["mechanism"]["stages"]}
apply_keep = _presets.apply_keep


def als_change(step):
    """Severity step -> (extra neurolib params, per-node keep factor for Cmat), from the engine."""
    c = _presets.model_change(ALS, step, _DOC["baseline"])
    return {"ext_exc_current": c.ext_exc_current, "ext_inh_current": c.ext_inh_current}, c.keep
