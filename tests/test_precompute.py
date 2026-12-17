"""P-2: result shard pieces, written before pipeline/precompute.py (rule 6). Doc 05 section 2 and 3. Pure numpy: no neurolib.
Run: spike/.venv/Scripts/python tests/test_precompute.py"""
import copy
import json
import sys
from pathlib import Path
import numpy as np
from brainiac_engine import presets

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
import precompute  # noqa: E402  ImportError until P-2 lands

doc = presets.load()
als, base = presets.preset(doc, "als"), doc["baseline"]
DT = base["params"]["dt"]

# G1 the grid is 6 x (1 + 2) = 18 points, in the preset's axis order, with target omitted when stim is none.
grid = precompute.grid(als)
assert len(grid) == 18
ids = [g["id"] for g in grid]
assert len(set(ids)) == 18
assert "als/sev=0/stim=none" in ids and "als/sev=0.6/stim=tms/target=Precentral_L" in ids and "als/sev=1/stim=tms/target=Precentral_R" in ids
assert all("target" not in g["settings"] for g in grid if g["settings"]["stim"] == "none")
assert [g["step"] for g in grid if g["settings"]["stim"] == "none"] == [0, 1, 2, 3, 4, 5]

# G2 build_point on a synthetic run: the doc 05 Result shape and sizes.
rng = np.random.default_rng(0)
rate = np.abs(rng.normal(3, 1, size=(80, int(10_000 / DT))))
pt = precompute.build_point(rate, als, base, grid[0]["settings"], seed=0)
assert pt["seed"] == 0 and pt["settings"] == {"sev": 0, "stim": "none"}
m = pt["metrics"]
assert len(m["region_activity"]) == 80 and len(m["burst_rate_per_s"]) == 80 and 0 <= m["global_sync"] <= 1
assert "fc_summary" not in m and "fc_matrix" not in pt and "seizure_flag" not in m
assert len(m["evoked_window_rate_hz"]) == 80, "present at stim=none too, so the browser can subtract (doc 05)"
ts = pt["timeseries"]
assert ts["regions"] == [0, 1] and ts["dt_ms"] == 5 and len(ts["values"]) == 2 and len(ts["values"][0]) == 1600
assert len(pt["psd"]["freqs_hz"]) == 141 and len(pt["psd"]["values"]) == 2 and len(pt["psd"]["values"][0]) == 141
assert np.isclose(m["region_activity"][0], rate[0, int(2000 / DT):].mean(), atol=1e-4), "activity is over the 8 s after the 2 s warm-up"
json.dumps(pt)  # plain numbers only

# G3 a preset without a TMS block has no evoked field.
bare = copy.deepcopy(als); bare.pop("stimulation")
assert "evoked_window_rate_hz" not in precompute.build_point(rate, bare, base, {"sev": 0, "stim": "none"}, seed=0)["metrics"]

# G4 shard assembly: schema tag, one preset, hash from the run keys, regions in model order.
shard = precompute.assemble("als", {"als/sev=0/stim=none": pt}, ["k1", "k2"])
assert shard["schema"] == "result-shard/1" and shard["preset_id"] == "als" and shard["explanations"] == {}
assert len(shard["results_hash"]) == 12 and len(shard["regions"]) == 80
assert precompute.assemble("als", {}, ["k2", "k1"])["results_hash"] == shard["results_hash"], "order of the run keys must not matter"

# G5 connectivity summary: motor pair is the Fisher-z mean over runs with its run-to-run range; mean is over all region pairs.
def _fc(motor, rest):
    f = np.full((80, 80), float(rest)); np.fill_diagonal(f, 1.0); f[0, 1] = f[1, 0] = motor
    return f
fs = precompute.fc_summary([_fc(0.2, 0.1), _fc(0.6, 0.3)])
assert fs["motor_network_mean"] == round(float(np.tanh((np.arctanh(0.2) + np.arctanh(0.6)) / 2)), 3)
assert fs["motor_network_range"] == [0.2, 0.6]
assert np.isclose(fs["mean"], 0.2, atol=1e-3)

print("PASS: G1-G5 grid, point shape and sizes, no evoked without a block, shard assembly")
