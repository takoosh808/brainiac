"""B-1 step 8: is the evo0 baseline safe to build signatures on? (advisor Q1/Q3)
1. Regime: with noise off, do rates settle (fixed point) or keep oscillating (limit cycle)?
2. Rate noise floor: seed-to-seed SD of each node's mean E rate (the measure stimulation tests will use).
3. FC noise floor: mean |dFC| between the saved 5-min BOLD FCs of different seeds (fit_check.py output)."""
import itertools
import numpy as np
from neurolib.utils.loadData import Dataset
from sim import EVO0, make_model

ds = Dataset("hcp")
DUR, SKIP = 10_000, 2_000  # ms; spike choice: 10 s runs, first 2 s dropped as transient


def rates(seed, **over):
    m = make_model(ds, seed=seed); m.params.update(EVO0, duration=DUR, **over); m.run()
    return m.output[:, int(SKIP / m.params["dt"]):]  # E rates, Hz, (80, T)


# 1. Regime
r0 = rates(0, sigma_ou=0.0)
half = r0[:, r0.shape[1] // 2:]
print(f"noise off: per-node rate SD over last 4 s  max {half.std(axis=1).max():.4f} Hz  "
      f"median {np.median(half.std(axis=1)):.4f} Hz  mean rate {half.mean():.3f} Hz")
r = rates(0)
x = r.mean(axis=0) - r.mean()
f = np.fft.rfftfreq(x.size, EVO0["dt"] / 1000); p = np.abs(np.fft.rfft(x)) ** 2
band = f > 0.5
print(f"noise on : mean-rate spectral peak {f[band][p[band].argmax()]:.1f} Hz, "
      f"peak/median power {p[band].max() / np.median(p[band]):.1f}")

# 1b. Regime detail (advisor review 2 Q4): per-node peak frequency, time above 10 Hz, single node
fn = np.fft.rfftfreq(r.shape[1], EVO0["dt"] / 1000)
pn = np.abs(np.fft.rfft(r - r.mean(axis=1, keepdims=True), axis=1)) ** 2
pk = fn[fn > 0.5][pn[:, fn > 0.5].argmax(axis=1)]
print(f"per-node peak freq: median {np.median(pk):.1f} Hz, IQR {np.percentile(pk, 25):.1f}-{np.percentile(pk, 75):.1f}, "
      f"range {pk.min():.1f}-{pk.max():.1f} Hz")
up = (r > 10).mean(axis=1)
print(f"fraction of time above 10 Hz per node: median {np.median(up):.3f}, max {up.max():.3f}")
from neurolib.models.aln import ALNModel
for sig in (0.0, EVO0["sigma_ou"]):
    s1 = ALNModel(seed=0); s1.params.update({k: v for k, v in EVO0.items() if k not in ("Ke_gl", "signalV")},
                                            sigma_ou=sig, duration=DUR); s1.run()
    x1 = s1.output[0, int(SKIP / EVO0["dt"]):]
    print(f"single node, sigma_ou {sig}: mean {x1.mean():.3f} Hz, SD {x1[x1.size // 2:].std():.4f} Hz, max {x1.max():.2f} Hz")

# 2. Rate noise floor over 5 seeds
means = np.array([rates(s).mean(axis=1) for s in range(5)])  # (5, 80)
sd = means.std(axis=0, ddof=1)
print(f"rate noise floor: seed SD per node  median {np.median(sd):.4f}  max {sd.max():.4f} Hz  "
      f"(mean rate {means.mean():.3f} Hz)")

# 3. FC noise floor from saved BOLD FCs
import os
from fit_check import fc_path
fcs = [np.load(fc_path("evo0", s)) for s in range(12) if os.path.exists(fc_path("evo0", s))]
assert len(fcs) >= 2, "run fit_check.py evo0 <seeds> first"
iu = np.triu_indices(80, 1)
d = [np.abs(a[iu] - b[iu]).mean() for a, b in itertools.combinations(fcs, 2)]
print(f"FC noise floor ({len(fcs)} seeds, {len(d)} pairs): mean|dFC| {np.mean(d):.4f} "
      f"(range {min(d):.4f}-{max(d):.4f}), healthy mean FC {np.mean([a[iu].mean() for a in fcs]):.4f}")
