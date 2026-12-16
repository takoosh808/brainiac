"""B-1 step 5: which ALN parameters accept a per-region array (needed for ALS motor-cortex changes)?
Test: set node 0 to a changed value, all others default. Pass = runs, and node 0's rate changes vs baseline
while a distant node's change is smaller. Spike-only values, not product parameters."""
import numpy as np
from neurolib.utils.loadData import Dataset
from sim import make_model
ds = Dataset("hcp")

def rates(name=None, val=None):
    m = make_model(ds); m.params["duration"] = 2000
    if name:
        arr = np.full(80, float(np.asarray(m.params[name]).mean())); arr[0] = val
        m.params[name] = arr
    m.run()
    return m.output[:, m.output.shape[1] // 2:].mean(axis=1)

base = rates()
far = int(np.argmin(ds.Cmat[0]))  # weakest-connected node to 0
for name, val in [("mue_ext_mean", 1.2), ("mui_ext_mean", 0.1), ("Jee_max", 3.2), ("Jei_max", -2.0),
                  ("Jie_max", 3.4), ("Jii_max", -1.0), ("b", 20.0), ("a", 5.0), ("sigma_ou", 0.2), ("Ke_gl", 400.0)]:
    try:
        r = rates(name, val)
        print(f"{name:14} OK    node0 {base[0]:6.2f}->{r[0]:6.2f}   far node {far} {base[far]:6.2f}->{r[far]:6.2f}", flush=True)
    except Exception as e:
        print(f"{name:14} FAIL  {type(e).__name__}: {str(e).splitlines()[0][:90]}", flush=True)
