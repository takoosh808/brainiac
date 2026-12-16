"""B-3 draft check: does the ALS preset's rate signature hold? (advisor review 2026-12-10, Q4)

PRE-REGISTERED (written before any ALS-draft data existed), ADR 0006 stimulation-test design:
- Measure: mean E rate over Precentral_L and _R (nodes 0, 1), 8 s window of a 10 s run, 5 seeds,
  each step paired with step 0 on the same seed.
- Pass: at steps 1 and 2, the mean paired difference is positive and exceeds 3 x SE; and step 2 > step 1.
- Steps 3-5 are reported for information only (no claim). Resumable: results saved under als/."""
import os
from multiprocessing import Pool
import numpy as np
from neurolib.utils.loadData import Dataset
from sim import EVO0, PRECENTRAL, run_key, make_model, save_atomic, worker_count, als_change, apply_keep

SEEDS, STEPS = range(5), range(6)
DUR, SKIP = 10_000, 2_000
JOB_GB = 0.3  # same 10 s run as stim_sweep.py


def job(args):
    seed, step = args
    params, keep = als_change(step)
    out = f"als/{run_key(params={**EVO0, **params}, keep=keep, seed=seed, duration=DUR, skip=SKIP)}.npy"
    if not os.path.exists(out):
        ds = Dataset("hcp")
        m = make_model(ds, apply_keep(ds.Cmat, keep), seed=seed); m.params.update(EVO0, duration=DUR, **params)
        m.run()
        save_atomic(out, m.output[:, int(SKIP / m.params["dt"]):].mean(axis=1))
    return args, np.load(out)


if __name__ == "__main__":
    os.makedirs("als", exist_ok=True)
    jobs = [(s, k) for s in SEEDS for k in STEPS]
    with Pool(worker_count(JOB_GB, len(jobs))) as p:
        r = dict(p.imap_unordered(job, jobs))
    means, failed = {}, False
    for k in STEPS[1:]:
        d = np.array([r[(s, k)][PRECENTRAL].mean() - r[(s, 0)][PRECENTRAL].mean() for s in SEEDS])
        mu, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
        means[k] = mu
        verdict = ("PASS" if mu > 3 * se else "FAIL") if k in (1, 2) else "info"
        failed |= verdict == "FAIL"
        print(f"step {k}: precentral dRate {mu:+.4f} Hz  SE {se:.4f}  {verdict}", flush=True)
    order_ok = means[2] > means[1]
    print(f"step 2 > step 1: {'PASS' if order_ok else 'FAIL'}")
    if failed or not order_ok:
        raise SystemExit(1)  # the expected signature failed: rule 6
