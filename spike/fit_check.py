"""B-1 step 7: do neurolib's published hcp fits hold at 5 min BOLD?
Usage: fit_check.py <candidate>[,<candidate>...] <seed>...
Jobs run in a pool capped by free RAM. A seed whose fc_<candidate>_s<seed>.npy exists is not rerun (resume).
Values copied verbatim from neurolib examples/example-2.2-evolution-brain-network-aln-resting-state-fit.ipynb
(master, fetched 2026-12-10): 'evo0' = printed best individual (cell 16); 'rs' = 'Resting state fits' (cell 4). dt 0.2 as in the notebook."""
import os, sys, time
from multiprocessing import Pool
import numpy as np
from neurolib.utils.loadData import Dataset
import neurolib.utils.functions as func
from sim import EVO0, PRECENTRAL, run_key, make_model, run_bold, save_atomic, peak_gb, worker_count, als_change, apply_keep


def inh(nodes, val):
    e = np.zeros((80, 1)); e[nodes] = val
    return e


def cut(nodes):
    keep = np.ones(80); keep[nodes] = 0.0
    return keep


ALS3_PARAMS, ALS3_KEEP = als_change(3)
ALS5_PARAMS, ALS5_KEEP = als_change(5)
# name -> (params, per-node Cmat keep factor or None). Same seed = same initial conditions, so conditions pair by seed.
# als_stepK = the ALS preset (content/presets.yaml) at severity step K.
# SPIKE-ONLY PLACEHOLDERS (rule 1, not product values): lesion0 = Precentral_L disconnected;
# als_spike = -0.5 extra inhibitory-population input on both precentral nodes (advisor's "lost inhibition" direction).
CANDIDATES = {
    "evo0": (EVO0, None),
    "rs": (dict(mue_ext_mean=1.57, mui_ext_mean=1.6, sigma_ou=0.09, b=5.0, signalV=2), None),
    "lesion0": (EVO0, cut([0])),
    "als_spike": ({**EVO0, "ext_inh_current": inh(PRECENTRAL, -0.5)}, None),
    "als_step3": ({**EVO0, **ALS3_PARAMS}, ALS3_KEEP),
    "als_step5": ({**EVO0, **ALS5_PARAMS}, ALS5_KEEP),
}
RUN = dict(dt=0.2, duration=5 * 60 * 1000)


def fc_path(name, seed):
    """Result file for one condition and seed, keyed by every input of the run (eng review D3, code review)."""
    params, keep = CANDIDATES[name]
    return f"fc_{name}_{run_key(params={**params, **RUN}, keep=keep, seed=seed, bold='fc(BOLD[:, 5:])')}.npy"


JOB_GB = 0.5  # measured peak 0.31 GB per 5-min run at dt 0.2 (FINDINGS.md); re-measure if duration or dt change


def job(args):
    name, seed = args
    ds, out = Dataset("hcp"), fc_path(name, seed)
    if os.path.exists(out):
        fc, note = np.load(out), "resumed"
    else:
        params, keep = CANDIDATES[name]
        cmat = None if keep is None else apply_keep(ds.Cmat, keep)
        m = make_model(ds, cmat, seed=seed); m.params.update(params, **RUN)
        t = time.perf_counter(); run_bold(m); dt = time.perf_counter() - t
        fc = func.fc(m.BOLD.BOLD[:, 5:]); save_atomic(out, fc)
        note = f"{dt:6.1f} s  max rate {m.output.max():.1f}  peak {peak_gb():.2f} GB"
    emp = np.mean([func.matrix_correlation(fc, f) for f in ds.FCs])
    return f"{name} seed {seed}: FC-emp corr {emp:.3f}  {note}"


if __name__ == "__main__":
    jobs = [(n, int(s)) for n in sys.argv[1].split(",") for s in sys.argv[2:]]
    with Pool(worker_count(JOB_GB, len(jobs))) as p:
        for line in p.imap_unordered(job, jobs):
            print(line, flush=True)
