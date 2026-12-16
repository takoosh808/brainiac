"""B-1 step 10: stimulation response at evo0, paired by seed (ADR 0006, advisor review 2 Q2).

Each run: 10 s, constant extra excitatory input on node 0 (Precentral_L) for the whole run,
mean E rate per node over 2-10 s (8 s window, about 40 bursts at about 5 per second). Amplitudes are SPIKE-ONLY placeholders
(the same scale as the first B-1 sweep, in git history), used to find where the response is monotonic, not product values.
PRE-REGISTERED pass, per amplitude: over 5 seeds, the mean paired difference (stim - no-stim, same seed) at node 0
has the sign of the amplitude and |mean| > 3 x SE. Monotonic range = longest run of amplitudes with increasing means.
Spread: Spearman correlation, across the other 79 nodes, of rate change vs Cmat weight to node 0 (expected positive).
Resumable: each (seed, amplitude) result is saved to stim/ and reused."""
import os
from multiprocessing import Pool
import numpy as np
from scipy.stats import spearmanr
from neurolib.utils.loadData import Dataset
from sim import EVO0, make_model, run_key, save_atomic, worker_count

AMPS = [-0.5, -0.2, -0.1, 0.0, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
SEEDS = range(5)
DUR, SKIP, NODE = 10_000, 2_000, 0
JOB_GB = 0.3  # shortcut: not measured for 10 s runs; the 5-min BOLD peak was 0.31 GB, so this is generous; measure the peak in B-7


def job(args):
    seed, amp = args
    out = f"stim/{run_key(params=EVO0, node=NODE, amp=amp, seed=seed, duration=DUR, skip=SKIP)}.npy"
    if not os.path.exists(out):
        ds = Dataset("hcp")
        m = make_model(ds, seed=seed); m.params.update(EVO0, duration=DUR)
        e = np.zeros((80, 1)); e[NODE] = amp; m.params["ext_exc_current"] = e
        m.run()
        save_atomic(out, m.output[:, int(SKIP / m.params["dt"]):].mean(axis=1))
    return args, np.load(out)


if __name__ == "__main__":
    os.makedirs("stim", exist_ok=True)
    jobs = [(s, a) for s in SEEDS for a in AMPS]
    with Pool(worker_count(JOB_GB, len(jobs))) as p:
        r = dict(p.imap_unordered(job, jobs))
    cw = Dataset("hcp").Cmat[NODE]
    others = [i for i in range(80) if i != NODE]
    means = []
    for a in AMPS:
        d = np.array([r[(s, a)] - r[(s, 0.0)] for s in SEEDS])  # (seeds, 80) paired differences
        mu, se = d[:, NODE].mean(), d[:, NODE].std(ddof=1) / np.sqrt(len(SEEDS))
        means.append(mu)
        if a == 0.0:
            print(f"amp {a:+.2f}  reference (no stim): node0 rate {np.mean([r[(s, a)][NODE] for s in SEEDS]):.3f} Hz")
            continue
        ok = np.sign(mu) == np.sign(a) and abs(mu) > 3 * se
        rho = spearmanr(cw[others], d[:, others].mean(axis=0)).statistic
        print(f"amp {a:+.2f}  node0 dRate {mu:+.4f} Hz  SE {se:.4f}  {'PASS' if ok else 'FAIL'}  "
              f"paired SD {d[:, NODE].std(ddof=1):.4f}  spread rho(Cmat, dRate) {rho:+.2f}")
    inc = np.diff(means) > 0
    best, start, run = (0, 0), 0, 0
    for i, up in enumerate(inc):
        run = run + 1 if up else 0
        if run > best[0]: best = (run, i + 1 - run)
    lo, hi = best[1], best[1] + best[0]
    print(f"monotonic (increasing) range: amp {AMPS[lo]:+.2f} to {AMPS[hi]:+.2f}")
