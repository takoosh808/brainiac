"""B-6: pulses built by stimulation.run_inputs land at their intended output time in neurolib (ADR 0008).
Measured, not assumed: startind depends on Dmat, signalV and the neurolib version, so this runs in check.py on every commit.
Run: spike/.venv/Scripts/python tests/test_pulse_landing.py"""
import copy
import sys
from pathlib import Path
import numpy as np
from neurolib.utils.loadData import Dataset
from brainiac_engine import presets, stimulation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "spike"))
from sim import make_model, run_key  # noqa: E402  the spike's single place that builds a model

doc = presets.load()
base = doc["baseline"]
DT, DUR = base["params"]["dt"], 300
STEPS = int(DUR / DT)
ds = Dataset("hcp")
als = copy.deepcopy(presets.preset(doc, "als"))
als["stimulation"]["tms"].update(start_ms=100, bursts=1, pulses_per_burst=1)  # one 5 ms pulse meant for output time 100 ms


def run(step, stim, amp=None):
    m = make_model(ds, seed=0); m.params.update(base["params"], duration=DUR)
    startind = m.getMaxDelay() + 1
    p = als
    if amp is not None:
        p = copy.deepcopy(als); p["stimulation"]["tms"]["amplitude_x_mue"] = amp
    r = stimulation.run_inputs(p, step, stim, "Precentral_L" if stim == "tms" else None, base, startind, STEPS)
    assert m.params["duration"] / DT == STEPS, "the input length must match the run (a too-long input may be cut from the left)"
    m.params["ext_exc_current"], m.params["ext_inh_current"] = r.ext_exc_current, r.ext_inh_current
    m.run()  # never chunkwise with stimulation: chunks would slice the input
    return m.output[0].copy(), startind


# L1 the first output that differs from the unstimulated run is at 100.0 ms.
quiet, _ = run(0, "none")
pulsed, startind = run(0, "tms")
j = np.flatnonzero(quiet != pulsed)[0]
assert abs((j + 1) * DT - 100.0) < 1e-9, f"pulse landed at {(j + 1) * DT} ms, meant for 100.0 ms (startind {startind})"

# L2 amplitude 0 gives bitwise the same output as no stimulation at an ALS step: the mixed (N, T) and (N, 1) shapes and the sum order.
base3, _ = run(3, "none")
zero3, _ = run(3, "tms", amp=0)
assert (base3 == zero3).all(), "a zero-strength train changed the output"

# L3 run_key: a small array keeps its old name (existing caches stay valid); a large one differs by content and is cheap to hash.
small = np.arange(6.0).reshape(6, 1)
import hashlib, json
assert run_key(a=small) == hashlib.sha256(json.dumps({"a": small.tolist(), "libs": __import__("sim").LIBS}, sort_keys=True).encode()).hexdigest()[:12]
big = np.zeros((80, 50021)); big2 = big.copy(); big2[3, 77] = 1.0
assert run_key(a=big) != run_key(a=big2) and run_key(a=big) == run_key(a=big.copy())

print(f"PASS: L1 pulse lands at 100.0 ms (startind {startind}), L2 zero-strength train equals no stimulation at ALS step 3")
