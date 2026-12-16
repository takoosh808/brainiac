"""B-7: result metrics from a rate array, written before measures.py (rule 6). Definitions are doc 05 section 3 and 9 (B-2 results).
Run: spike/.venv/Scripts/python tests/test_measures.py     Pure numpy/scipy: no neurolib."""
import numpy as np
from brainiac_engine import measures

DT = 0.2
FS = 1000 / DT
n = int(8000 / DT)  # the 8 s window after the 2 s warm-up

# M1 region_activity: mean rate per region over the window, Hz.
r = np.vstack([np.full(n, 3.0), np.full(n, 7.5)])
assert np.allclose(measures.region_activity(r), [3.0, 7.5])

# M2 burst_rate_per_s: a burst starts when the rate rises past 10 Hz, and re-arms only after it falls below 5 Hz.
r = np.zeros((2, n))
for k in range(40):                                  # row 0: 40 bursts of 6 ms in 8 s -> 5 per second
    r[0, k * 1000 + 100: k * 1000 + 130] = 20.0
r[1, 100:130] = 20.0; r[1, 200:230] = 7.0             # row 1: a burst, then a 7 Hz bump that is below the 10 Hz start threshold
r[1, 300:330] = 20.0                                  # the rate fell to 0 (below 5) after the first burst, so it re-armed: second burst
assert np.allclose(measures.burst_rate_per_s(r, DT), [5.0, 2 / 8])
flat = np.full((1, n), 12.0)                          # starts above the threshold and never rises through it: no burst
assert measures.burst_rate_per_s(flat, DT)[0] == 0.0

# M3 global_sync: mean pairwise correlation of 1 ms block means, clipped at 0.
rng = np.random.default_rng(0)
shared = rng.normal(size=n)
same = np.vstack([shared, shared, shared])
assert abs(measures.global_sync(same, DT) - 1.0) < 1e-9
anti = np.vstack([shared, -shared])
assert measures.global_sync(anti, DT) == 0.0          # negative mean is clipped at 0
indep = rng.normal(size=(6, n))
assert 0.0 <= measures.global_sync(indep, DT) < 0.05

# M4 block_mean: 5 ms steps give 1,600 samples for 8 s; each is the mean of 25 raw samples.
x = np.arange(n, dtype=float)[None, :]
b = measures.block_mean(x, 5, DT)
assert b.shape == (1, 1600) and np.isclose(b[0, 0], np.mean(np.arange(25)))

# M5 psd: 0 to 70 Hz at 0.5 Hz = 141 bins; a 12 Hz sine peaks at 12 Hz.
t = np.arange(n) / FS
sine = np.sin(2 * np.pi * 12 * t)[None, :]
f, p = measures.psd(sine, DT)
assert len(f) == 141 and f[0] == 0.0 and f[-1] == 70.0 and f[int(np.argmax(p[0]))] == 12.0

print("PASS: M1-M5 region_activity, burst_rate_per_s, global_sync, block_mean, psd")
