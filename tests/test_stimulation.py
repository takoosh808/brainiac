"""B-6 tests, written before stimulation.py exists (rule 6, ADR 0008 design). Assert-script style, like spike/test_als_preset.py.
Run: spike/.venv/Scripts/python tests/test_stimulation.py     Pure numpy: no neurolib, no simulation.
Expected to FAIL until engine/brainiac_engine/stimulation.py exists."""
import copy
import pathlib
import numpy as np
from brainiac_engine import presets
from brainiac_engine.regions import indices
from brainiac_engine import stimulation  # ImportError until B-6 lands

doc = presets.load()
base = doc["baseline"]
DT = base["params"]["dt"]
MUE = base["params"]["mue_ext_mean"]
STARTIND, STEPS = 21, int(10_000 / DT)

# The ADR 0008 TMS block. presets.yaml gets the same values; the test carries its own copy so a typo there is caught here.
TMS = dict(kind="itbs", start_ms=4000, bursts=10, burst_every_ms=200, pulses_per_burst=3, pulse_every_ms=20,
           pulse_width_ms=5, amplitude_x_mue=8, evoked_window_ms=60, simplifications=["x"], citations=[])
als = copy.deepcopy(presets.preset(doc, "als"))
als["stimulation"] = {"tms": TMS}
ONSETS = [4000 + b * 200 for b in range(10)]
PULSE_T = [t0 + p * 20 for t0 in ONSETS for p in range(3)]
W = int(round(5 / DT))  # 25 samples per 5 ms pulse


def inputs(step=0, stim="tms", target="Precentral_L"):
    return stimulation.run_inputs(als, step, stim, target, base, STARTIND, STEPS)


# T1 pulse timing and amplitude (ADR 0008 / FINDINGS B-16: a pulse for time t lands at startind + round(t/dt) - 2).
r = inputs(step=0)
assert r.ext_exc_current.shape == (80, STARTIND + STEPS), r.ext_exc_current.shape
want = sorted(STARTIND + int(round(t / DT)) - 2 + k for t in PULSE_T for k in range(W))
got = np.flatnonzero(r.ext_exc_current[0])
assert list(got) == want, (len(got), len(want))
assert len(want) == 10 * 3 * W and len(set(want)) == len(want)  # 750 samples, no pulse overlaps another
assert np.allclose(r.ext_exc_current[0, got], 8 * MUE)           # level 8 = 1.246 mV/ms at evo0
assert not r.ext_exc_current[1:].any(), "only the target row may carry pulses"
assert r.ext_inh_current.shape == (80, 1) and not r.ext_inh_current.any()

# T2 the other target; the pulses move to its row only.
r = inputs(step=0, target="Precentral_R")
assert np.flatnonzero(r.ext_exc_current.any(axis=1)).tolist() == [1]

# T3 ALS static drive plus pulses on the same node: the sum, not either alone.
r = inputs(step=3)  # drive_k = 1, stage I weakened
assert r.ext_exc_current[0, 0] == MUE and r.ext_exc_current[1, 0] == MUE        # static drive at both precentral nodes, before the train
assert np.allclose(r.ext_exc_current[0, got], MUE + 8 * MUE)                    # drive plus pulse inside a pulse
assert np.allclose(r.ext_exc_current[1], MUE), "the other precentral node keeps only its static drive"
assert not r.ext_exc_current[2:].any()
assert np.allclose(r.ext_inh_current[[0, 1], 0], -base["params"]["mui_ext_mean"])
assert (r.keep < 1).any(), "the keep factors of the severity step are passed through"
assert (r.keep == presets.model_change(als, 3, base).keep).all()

# T4 no stimulation returns exactly the severity-only change, in the old (N, 1) shape.
r = inputs(step=3, stim="none", target=None)
c = presets.model_change(als, 3, base)
assert r.ext_exc_current.shape == (80, 1) and (r.ext_exc_current == c.ext_exc_current).all()
assert (r.ext_inh_current == c.ext_inh_current).all() and (r.keep == c.keep).all()

# T5 bad calls raise ValueError.
for name, args in {
    "tms without a target": dict(stim="tms", target=None),
    "none with a target": dict(stim="none", target="Precentral_L"),
    "target not in the target axis": dict(stim="tms", target="Frontal_Sup_2_L"),
    "stim not in the stim axis": dict(stim="dbs", target="Precentral_L"),
}.items():
    try:
        inputs(step=0, **args)
    except ValueError:
        continue
    raise AssertionError(f"run_inputs accepted: {name}")

# T6 evoked window: half-open (onset, onset + 60 ms], and output index j holds time (j + 1) x dt.
rate = np.tile((np.arange(STEPS) + 1) * DT, (80, 1))        # rate at index j equals its own time in ms
e = stimulation.evoked_window_rate(rate, als, DT)
assert e.shape == (80,)
assert np.allclose(e, np.mean(ONSETS) + 30.1)               # window times onset+0.2 .. onset+60.0 average to onset + 30.1
# A window that runs past the end of the run is an error, not a silent shorter mean.
try:
    stimulation.evoked_window_rate(rate[:, :int(5000 / DT)], als, DT)
except ValueError:
    pass
else:
    raise AssertionError("evoked_window_rate accepted a run that ends before the last window")

# T7 a train that does not fit in the given steps is an error.
try:
    stimulation.run_inputs(als, 0, "tms", "Precentral_L", base, STARTIND, int(5000 / DT))
except ValueError:
    pass
else:
    raise AssertionError("run_inputs accepted a train longer than the run")

# T8 loader rejections for the stimulation block (each case must raise). The real presets.yaml must pass.
import yaml
from brainiac_engine import CONTENT
raw = yaml.safe_load((CONTENT / "presets.yaml").read_text(encoding="utf-8"))
assert raw["presets"][0]["stimulation"]["tms"]["amplitude_x_mue"] == 8 and raw["presets"][0]["stimulation"]["tms"]["pulse_width_ms"] == 5
tms = lambda d: d["presets"][0]["stimulation"]["tms"]
bad_cases = {
    "tms on the axis, no block": lambda d: d["presets"][0].pop("stimulation"),
    "block, but tms not on the axis": lambda d: d["presets"][0]["axes"][1].__setitem__("values", ["none"]),
    "window 60.1 ms is not a multiple of dt": lambda d: tms(d).__setitem__("evoked_window_ms", 60.1),
    "windows overlap": lambda d: tms(d).__setitem__("evoked_window_ms", 250),
    "starts inside the 2 s warm-up": lambda d: tms(d).__setitem__("start_ms", 1000),
    "last window runs past the run": lambda d: tms(d).__setitem__("start_ms", 9000),
    "burst longer than burst_every_ms": lambda d: tms(d).__setitem__("pulses_per_burst", 20),
    "pulses merge (width == spacing)": lambda d: tms(d).__setitem__("pulse_width_ms", 20),
    "sensory (not in the schema yet)": lambda d: d["presets"][0]["axes"][1].__setitem__("values", ["none", "tms", "sensory"]),
    "zero amplitude (schema)": lambda d: tms(d).__setitem__("amplitude_x_mue", 0),
    "no simplifications (schema)": lambda d: tms(d).__setitem__("simplifications", []),
    "unknown field (schema)": lambda d: tms(d).__setitem__("extra", 1),
}
tmp = pathlib.Path(__file__).resolve().parent / "_bad_presets.yaml"
try:
    for name, mutate in bad_cases.items():
        d = copy.deepcopy(raw); mutate(d)
        tmp.write_text(yaml.safe_dump(d), encoding="utf-8")
        try:
            presets.load(tmp)
        except presets.InvalidPresets:
            continue
        raise AssertionError(f"loader accepted: {name}")
finally:
    tmp.unlink(missing_ok=True)
good = copy.deepcopy(raw); tms(good)["evoked_window_ms"] = 60  # the boundary the 60.1 case sits next to
tmp.write_text(yaml.safe_dump(good), encoding="utf-8")
try:
    presets.load(tmp)
finally:
    tmp.unlink(missing_ok=True)

print("PASS: T1-T8 pulse timing, ALS plus TMS sum, no-stimulation shape, bad calls, evoked window convention")
