"""B-6 signature test: does TMS behave sensibly on the ALS brain, not only the healthy one? (ADR 0008, "Advisor review of the design")

PRE-REGISTERED. Written 2026-12-15, before any ALS x TMS data existed. Do not edit the design below after the first run;
ADR 0008 cites the log. A change to this file after a run needs a new ADR note saying why.

Why: the stimulation strength (level 8 = 1.246 mV/ms, 5 ms pulses) was fixed on the healthy brain only. From ALS step 2 the
precentral nodes carry twice their background excitatory drive and no inhibitory drive, and the pulses add to that. Whether the
node settles afterwards, and how the response compares with healthy, was never measured.

DESIGN
- Runs: 5 seeds (0-4) x ALS steps 0-5 x {no stimulation, TMS at Precentral_L, TMS at Precentral_R} = 90 runs of 10 s.
  Step 0 is the healthy brain. A TMS run is paired with the no-stimulation run at the same step and seed.
  The seed goes to the model constructor, so paired runs share initial conditions and noise until the train starts at 4 s.
- Inputs: stimulation.run_inputs (the engine's only way to build a run's input). No parameter is changed or retuned here.
- Measures, per run, at the stimulated node t:
    E     = stimulation.evoked_window_rate: mean rate over (onset, onset + 60 ms] after each of the 10 burst onsets, from run start.
    after = mean rate over output times (8000, 10000] ms, which is 2 s after the train ends.
  d(k, t, s) = E_tms - E_none, paired within step k, target t and seed s.
- Pass rules (SE = sample SD / sqrt(5) of the 5 paired values; floor = 0.07 Hz, the rate noise floor, FINDINGS B-1):
  (F) Finite: every rate of every region is finite in every run. A failure blocks TMS points at that step.
  (S) Settles: |mean over seeds of (after_tms - after_none)| < max(3 x SE, floor), per step and target. A failure blocks TMS
      points at that step, and the owner decides. A latched high-activity state would fail here.
  (D0) Replication: at step 0, d has mean > 3 x SE and >= floor at both targets. This repeats the ADR 0008 ladder with a new
      script; a failure means the ladder result did not replicate, and it blocks everything.
  (D) Detection at steps 1-5: same rule as D0, reported per step and target. A failure is not an error: items about the
      response at that step are simply not built there.
  (A) ALS versus healthy at steps 1-5: per seed g = d(k, t, s) - d(0, t, s). Two-sided: it passes if |mean g| > 3 x SE of g.
      The tutor may mention a difference only if A passes and its sign is "larger in ALS" (mean g > 0). If A passes with the
      opposite sign, the Citations page says: "In this model, the motor area responded less to the pulses at this setting.
      That differs from clinical TMS studies in ALS." The strength is not retuned either way. A failure of A is not an error.
- Exit code 1 on any F, S or D0 failure. D and A are information, because no outcome is guaranteed (like ADR 0007's spillover test).
- Caveat for learner text, whatever the result: the model was given extra activity in the motor area, so a bigger response to pulses
  follows from that choice. It does not confirm the clinical finding.

Run (from the repo root, slow: 90 runs, resumable; results cache in spike/tms_evoked/):
    spike/.venv/Scripts/python tests/signatures/test_tms_evoked.py
Not in check.py: it takes too long for every commit."""
import copy
import os
import sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from neurolib.utils.loadData import Dataset
from brainiac_engine import presets, stimulation
from brainiac_engine.presets import RUN_MS

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "spike"))
from sim import EVO0, apply_keep, make_model, run_key, save_atomic, worker_count  # noqa: E402

CACHE = Path(__file__).resolve().parents[2] / "spike" / "tms_evoked"
DOC = presets.load()
ALS = presets.preset(DOC, "als")
BASE = DOC["baseline"]
DT = BASE["params"]["dt"]
STEPS = int(RUN_MS / DT)
SEEDS, LEVELS = range(5), range(6)
TARGETS = {"Precentral_L": 0, "Precentral_R": 1}   # node index in the saved (2, T) array and in the model
FLOOR = 0.07   # Hz, rate noise floor (FINDINGS B-1)
AFTER = (int(8000 / DT), int(RUN_MS / DT))   # output indices holding times (8000, 10000] ms
JOB_GB = 0.6   # measured 2026-12-15: peak 0.48 GB for one TMS job. The first run (2026-12-15) used 0.3, which only changes how many workers run, not the results.


def job(args):
    seed, step, stim, target = args
    ds = Dataset("hcp")
    keep = presets.model_change(ALS, step, BASE).keep
    m = make_model(ds, apply_keep(ds.Cmat, keep), seed=seed)
    m.params.update(EVO0, duration=RUN_MS)   # signalV must be the baseline's BEFORE startind is read: the delays depend on it
    startind = m.getMaxDelay() + 1
    r = stimulation.run_inputs(ALS, step, stim, target, BASE, startind, STEPS)
    out = CACHE / f"{run_key(params=EVO0, exc=r.ext_exc_current, inh=r.ext_inh_current, keep=r.keep, seed=seed, duration=RUN_MS, tms=ALS['stimulation']['tms'])}.npy"
    if not out.exists():
        m.params["ext_exc_current"], m.params["ext_inh_current"] = r.ext_exc_current, r.ext_inh_current
        assert m.params["duration"] / DT == STEPS
        m.run()   # never chunkwise: chunks would slice the input
        finite = bool(np.isfinite(m.output).all())   # F is checked over all 80 regions, then only the two targets are kept
        save_atomic(str(out), (m.output[[0, 1]] if finite else np.full((2, STEPS), np.nan)).astype(np.float32))
    return args, np.load(out)


def paired(a, b):
    """mean and SE of the per-seed differences a - b."""
    d = np.asarray(a) - np.asarray(b)
    return d.mean(), d.std(ddof=1) / np.sqrt(len(d))


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True)
    jobs = [(s, k, "none", None) for s in SEEDS for k in LEVELS] + \
           [(s, k, "tms", t) for s in SEEDS for k in LEVELS for t in TARGETS]
    with Pool(worker_count(JOB_GB, len(jobs))) as p:
        r = dict(p.imap_unordered(job, jobs))
    failed = False
    d = {}  # (step, target) -> per-seed paired evoked differences
    print("step target     d(Hz)    SE   |  settle(Hz)  SE  | S    D    A (ALS - healthy, Hz  SE)")
    for k in LEVELS:
        for t, node in TARGETS.items():
            tms = {s: r[(s, k, "tms", t)][node] for s in SEEDS}
            none = {s: r[(s, k, "none", None)][node] for s in SEEDS}
            if not all(np.isfinite(v).all() for v in [*tms.values(), *none.values()]):
                print(f"{k:4d} {t}  F FAIL: non-finite rates"); failed = True; continue
            # window and run settings come from the preset's block, so the test cannot drift from the pulses
            e = lambda x: stimulation.evoked_window_rate(x[None, :], ALS, DT)[0]
            d[(k, t)] = np.array([e(tms[s]) - e(none[s]) for s in SEEDS])
            mu, se = d[(k, t)].mean(), d[(k, t)].std(ddof=1) / np.sqrt(len(SEEDS))
            sm, sse = paired([tms[s][AFTER[0]:AFTER[1]].mean() for s in SEEDS], [none[s][AFTER[0]:AFTER[1]].mean() for s in SEEDS])
            settled = abs(sm) < max(3 * sse, FLOOR)
            detected = mu > 3 * se and mu >= FLOOR
            a = ""
            if k > 0 and (k, t) in d and (0, t) in d:
                gm, gse = paired(d[(k, t)], d[(0, t)])
                a = f"{'PASS' if abs(gm) > 3 * gse else 'no  '} {gm:+.2f} {gse:.2f}" + \
                    ("  (larger in ALS)" if abs(gm) > 3 * gse and gm > 0 else "  (SMALLER in ALS: Citations text applies)" if abs(gm) > 3 * gse else "")
            print(f"{k:4d} {t}  {mu:+7.2f} {se:5.2f}  |  {sm:+7.3f} {sse:5.3f} | {'PASS' if settled else 'FAIL'} {'PASS' if detected else 'no  '} {a}")
            failed |= not settled
            failed |= k == 0 and not detected   # D0: the ladder result must replicate
    print("\nF, S and D0 failures block TMS points; D and A are reported only (see the header).")
    if failed:
        raise SystemExit(1)
