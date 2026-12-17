"""Tests T1-T2 from the B-3 eng review (master-eng-review-20261210-232818), plus loader rejection cases.
Run: spike/.venv/Scripts/python tests/test_als_preset.py   (assert-script style, like test_determinism.py)
T3 (fingerprint) was dropped with fingerprint(): cached results are named by sim.run_key."""
import copy
import numpy as np
import yaml
from brainiac_engine import CONTENT, presets
from brainiac_engine.regions import REGIONS, UnknownRegion, indices

doc = presets.load()
als, base = presets.preset(doc, "als"), doc["baseline"]

# T1: region names map to the indices in ADR 0007's table, and regions.yaml still matches neurolib's atlas.
import sys; sys.path.insert(0, str(CONTENT.parent / "pipeline"))
from gen_regions import hcp_region_names
assert list(REGIONS) == hcp_region_names(), "content/regions.yaml is stale: rerun pipeline/gen_regions.py"
# Independent of the names: each region's hcp fiber lengths must follow its atlas distances in this order.
# Correct order: lowest per-region r 0.716. An off-by-one shift gives 0.270, a wrongly removed region 0.395, so 0.6
# catches a dataset reorder that regenerating regions.yaml would hide. Distance cannot catch a left/right swap or a
# swap of two neighbouring regions (0.675); the L/R order rests on neurolib's "LRLR" docs (FINDINGS, B-1).
from gen_regions import REMOVED
from neurolib.utils.atlases import AutomatedAnatomicalParcellation2
from neurolib.utils.loadData import Dataset
_c = AutomatedAnatomicalParcellation2().aal2_centers[:, [i for i in range(94) if i not in REMOVED]].T
_dist, _D = np.linalg.norm(_c[:, None] - _c[None], axis=2), Dataset("hcp").Dmat
_rows = []
for _i in range(80):
    _m = _D[_i] > 0; _m[_i] = False
    _rows.append(np.corrcoef(_dist[_i][_m], _D[_i][_m])[0, 1])
_r = min(_rows)
assert _r > 0.6, f"hcp fiber lengths do not follow regions.yaml order at {REGIONS[int(np.argmin(_rows))]} (r = {_r:.3f})"
stages = {s["id"]: s["regions"] for s in als["mechanism"]["stages"]}
ADR_0007 = {"I": [0, 1, 2, 3, 14, 15, 18, 19], "II": [4, 5], "III": list(range(20, 32)) + [54, 55]}
for sid, idx in ADR_0007.items():
    assert sorted(indices(stages[sid])) == idx, (sid, indices(stages[sid]))
assert indices(als["mechanism"]["drive_regions"]) == [0, 1]

# T2: model_change matches ADR 0007's severity map.
K = [0, 0.5, 1, 1, 1, 1]
WEAK = [set(), set(), set(), {"I"}, {"I", "II"}, {"I", "II", "III"}]
mue, mui = base["params"]["mue_ext_mean"], base["params"]["mui_ext_mean"]
for step in range(6):
    c = presets.model_change(als, step, base)
    assert np.allclose(c.ext_exc_current[[0, 1], 0], K[step] * mue) and not c.ext_exc_current[2:].any()
    assert np.allclose(c.ext_inh_current[[0, 1], 0], -K[step] * mui) and not c.ext_inh_current[2:].any()
    weakened = sorted(i for s in WEAK[step] for i in ADR_0007[s])
    assert list(np.flatnonzero(c.keep < 1)) == weakened, (step, np.flatnonzero(c.keep < 1))
w = presets.apply_keep(np.ones((80, 80)), presets.model_change(als, 5, base).keep)
assert w[0, 1] == 0.25 and w[0, 40] == 0.5 and w[40, 41] == 1.0  # both ends, one end, neither end

# Loader rejects bad content (each case must raise).
raw = yaml.safe_load((CONTENT / "presets.yaml").read_text(encoding="utf-8"))
bad_cases = {
    "misspelled region": lambda d: d["presets"][0]["mechanism"]["stages"][0]["regions"].append("Precentral_X"),
    "region in two stages": lambda d: d["presets"][0]["mechanism"]["stages"][1]["regions"].append("Precentral_L"),
    "step count != severity count": lambda d: d["presets"][0]["mechanism"]["steps"].pop(),
    "unknown stage weakened": lambda d: d["presets"][0]["mechanism"]["steps"][3]["weakened_stages"].append("IV"),
    "step 0 not healthy": lambda d: d["presets"][0]["mechanism"]["steps"][0].__setitem__("drive_k", 0.5),
    "unknown field (schema)": lambda d: d["presets"][0].__setitem__("extra", 1),
    "misspelled baseline param (schema)": lambda d: d["baseline"]["params"].__setitem__("sigma_OU", 0.05),
    "keep out of range (schema)": lambda d: d["presets"][0]["mechanism"].__setitem__("keep", 0),
    "duplicate preset id": lambda d: d["presets"].append(copy.deepcopy(d["presets"][0])),
    "severity not increasing": lambda d: d["presets"][0]["axes"][0].__setitem__("values", [0, 0.2, 0.2, 0.6, 0.8, 1.0]),
    "stage repeated in a step": lambda d: d["presets"][0]["mechanism"]["steps"][3]["weakened_stages"].append("I"),
    "stage dropped at a later step": lambda d: d["presets"][0]["mechanism"]["steps"][5].__setitem__("weakened_stages", ["II", "III"]),
    "signature test missing": lambda d: d["presets"][0]["expected_signature"].__setitem__("test", "tests/nope.py"),
}
tmp = CONTENT.parent / "spike" / "_bad_presets.yaml"
try:
    for name, mutate in bad_cases.items():
        d = copy.deepcopy(raw); mutate(d)
        tmp.write_text(yaml.safe_dump(d), encoding="utf-8")
        try:
            presets.load(tmp)
        except (presets.InvalidPresets, UnknownRegion):
            continue
        raise AssertionError(f"loader accepted: {name}")
finally:
    tmp.unlink(missing_ok=True)

for bad_step in (-1, 6):
    try:
        presets.model_change(als, bad_step, base)
    except ValueError:
        continue
    raise AssertionError(f"model_change accepted step {bad_step}")

print(f"PASS: T1 region mapping and order (lowest region r = {_r:.3f}), T2 severity map, {len(bad_cases)} rejection cases")
