"""ADR 0011: the pre-registered pass rules and the probe's input builder. Pure: no simulator. Written before pipeline/probe.py.
Run: spike/.venv/Scripts/python tests/test_probe.py"""
import json
import sys
from pathlib import Path
import numpy as np
from brainiac_engine import presets, stimulation
from brainiac_engine.regions import indices

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
import probe  # noqa: E402
from probe import Trial, classify  # noqa: E402


def five(d, after=0.0, after_all=0.0, ok=True):
    return [Trial(x, after, after_all, ok) for x in d]


good = five([3.0, 3.1, 2.9, 3.2, 2.8])
fresh = five([4.0, 4.1, 3.9, 4.2, 3.8])
# responds: both stages pass, and the number is the mean over all ten seeds
assert classify(good, fresh) == {"status": "responds", "d": 3.5}
# detection needs mean > 3 SE ...
noisy = five([5.0, -4.0, 6.0, -3.0, 1.0])
assert classify(noisy, None) == {"status": "no_reliable_response"}
# ... and mean >= the 0.07 Hz floor, however tight
assert classify(five([0.05] * 5), None) == {"status": "no_reliable_response"}
# a reliable drop is not a response
assert classify(five([-3.0, -3.1, -2.9, -3.2, -2.8]), None) == {"status": "no_reliable_response"}
# a stage 1 pass that does not replicate
assert classify(good, noisy) == {"status": "no_reliable_response"}
# settling, at the target and over the whole brain, in either stage
assert classify(five([3.0] * 5, after=0.5), None) == {"status": "unstable"}
assert classify(five([3.0] * 5, after_all=0.5), None) == {"status": "unstable"}
assert classify(good, five([3.0] * 5, after=0.5)) == {"status": "unstable"}
# inside the floor is settled
assert classify(five([3.0, 3.1, 2.9, 3.2, 2.8], after=0.06), fresh)["status"] == "responds"
# one bad run (non-finite, or not paired) makes the cell unstable
assert classify(good[:4] + [Trial(3.0, 0.0, 0.0, False)], None) == {"status": "unstable"}
assert classify(five([float("nan")] * 5), None) == {"status": "unstable"}
# a pass is never published unconfirmed
try:
    classify(good, None)
except ValueError:
    pass
else:
    raise AssertionError("a stage 1 pass with no stage 2 must raise")

# probe_inputs: pulses go into the named node and no other; run_inputs still refuses an off-axis target
doc = presets.load(); p = presets.preset(doc, "als"); base = doc["baseline"]
START, STEPS = 21, 50_000
r = stimulation.probe_inputs(p, 3, "Cuneus_L", base, START, STEPS)
static = presets.model_change(p, 3, base)
diff = r.ext_exc_current - static.ext_exc_current
node = indices(["Cuneus_L"])[0]
assert set(np.flatnonzero(np.abs(diff).sum(axis=1))) == {node}
same = stimulation.run_inputs(p, 3, "tms", "Precentral_L", base, START, STEPS)
assert (stimulation.probe_inputs(p, 3, "Precentral_L", base, START, STEPS).ext_exc_current == same.ext_exc_current).all()
try:
    stimulation.run_inputs(p, 3, "tms", "Cuneus_L", base, START, STEPS)
except ValueError:
    pass
else:
    raise AssertionError("run_inputs must keep its axis check")

# the committed table, once it exists, is complete and was made from the current presets
table = ROOT / "content" / "probe" / "als.json"
if table.exists():
    t = json.loads(table.read_text(encoding="utf-8"))
    assert t["inputs_hash"] == probe.inputs_hash(doc), "content/probe/als.json is stale: rerun pipeline/probe.py"
    assert len(t["steps"]) == 6 and all(len(s) == 80 for s in t["steps"])
    for s in t["steps"]:
        for c in s.values():
            assert ("d" in c) == (c["status"] == "responds"), c

print("PASS: probe rules and inputs")
