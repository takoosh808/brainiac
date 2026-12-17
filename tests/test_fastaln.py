"""The faster ALN kernel must give exactly the numbers neurolib gives: cached results and published signatures depend on it."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "spike"))
import numpy as np
from neurolib.utils.loadData import Dataset
import sim
import fastaln

ds = Dataset("hcp")
params, keep = sim.als_change(5)
pulse = np.zeros((80, 20_000)); pulse[0, 8_000:8_500] = 1.0  # time-varying input on one area, like a TMS run
cases = {"healthy": (None, {}), "ALS step 5": (sim.apply_keep(ds.Cmat, keep), params), "time-varying input": (None, {"ext_exc_current": pulse})}
bad = 0
for name, (cmat, extra) in cases.items():
    out = []
    for kernel in (fastaln.original, fastaln.fast):
        fastaln.TI.timeIntegration_njit_elementwise = kernel
        m = sim.make_model(ds, cmat, seed=3)
        m.params.update(sim.EVO0, **extra, dt=0.2, duration=3000)
        m.run()
        out.append(m.output.copy())
    ok = np.array_equal(*out)
    bad += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}: bit-identical to neurolib")
sys.exit(bool(bad))
