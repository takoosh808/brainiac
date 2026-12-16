"""B-2 follow-up: is there a per-region rhythm number stable enough to ship as `dominant_freq_hz`? (doc 05 section 9,
item 4). Context: in b2_batch.log the 8 s Welch peak jumped between seeds (healthy: 9.0, 12.5, 9.0, 4.0, 9.0 Hz).
ADR 0006's "8.9 Hz, IQR 8.9-8.9" came from one seed (seed 0, baseline_check.py), so it never measured seed spread.

PRE-REGISTERED (written before any of this data existed). Draft 1 was reviewed by the advisor on 2026-12-11 before
any run; this is draft 2 with the review's changes. Checked before writing it: a 10 s run is NOT the first 10 s of
a 30 s run with the same seed (max |diff| 67 Hz), so both lengths are run.

Runs: dt 0.2 ms, first 2 s dropped, seeds 0-9, 10 s and 30 s. Conditions: healthy (evo0); extra excitatory input to
Precentral_L (node 0) of +0.5 and +1.0 mV/ms, the stimulation sweep's levels (model probes, not product values);
ALS step 2 (the worst spread in b2_batch.log).

Candidates, per region:
- F1 peak of the Welch PSD (2 s Hann windows, 1-40 Hz) over the grid's 8 s window: what doc 05 specifies now.
- F2 the same peak over the 28 s window of a 30 s run (keeps the meaning, triples precompute: ~22 to ~66 CI min).
- F4 bursts per second over the 8 s window. A burst starts at a rising crossing of 10 Hz; the counter re-arms only
  after the rate falls below 5 Hz (hysteresis; 5 Hz is a design choice).
- F5 1000 / median interval between burst starts (ms), from F4's starts; NaN if fewer than 2.
(The spectral centroid was dropped: harmonics of narrow bursts pull it to about 20 Hz on synthetic data.)
A candidate PASSES if all hold:
- S1 defined: finite for every region-run, in every condition.
- S2 stable: in each of healthy, +1.0 and ALS step 2, at least 80% of regions have a seed SD (10 seeds) <= 1.0
  (Hz or bursts/s) and <= 10% of that condition's median value.
- S3 responsive: at node 0, +1.0 minus healthy, paired by seed, |mean| > 3 x SE. For F4 and F5, S3 is marked
  rate-confounded, and fails, if node 0 spends more than half its time above 10 Hz at +1.0.
- S4 visible in one run: |S3 effect| > 2 x node 0's healthy seed SD.
- S5 graded: node 0's +0.5 mean lies between healthy and +1.0.
Choice: F1 > F2 > F4 > F5. A burst measure is shipped as `burst_rate_per_s` (renamed in doc 05 and the glossary),
never as `dominant_freq_hz`. If none passes, the number is dropped, the spectrum chart (FR-2.3) shows the PSD curve
only, and "about 9 times per second" is removed from the baseline caveat.
Diagnostic (descriptive, not a gate), healthy 30 s runs: F1 in three non-overlapping 8 s windows. Within-run SD
(median region, mean over seeds) vs between-seed SD (median region, first window). Ratio >= 0.7: the peak hops
within a run ("irregular short bursts, roughly N per second"). Ratio <= 0.3: the state is set by the seed, and the
caveat must name both rhythms. Between: mixed, reported as such. Also counts of healthy 8 s F1 in <6, 6-11, >11 Hz.
Each run caches its Welch spectra and burst starts under b2f/ (keyed by sim.run_key), so analysis changes rerun
nothing."""
import os
from multiprocessing import Pool
import numpy as np
from scipy import signal
from neurolib.utils.loadData import Dataset
from sim import EVO0, run_key, make_model, save_atomic, worker_count, als_change

SEEDS = range(10)
SKIP, DT = 2_000, EVO0["dt"]
FS = 1000 / DT
W8 = int(8000 / DT)
DURS = (10_000, 30_000)
NODE = 0
JOB_GB = 1.2  # shortcut: 30 s runs hold 80 x 140,000 float64 = 90 MB of rates; not measured, generous; measure the peak in B-7


def conditions():
    out = {}
    for amp in (0.0, 0.5, 1.0):
        e = np.zeros((80, 1)); e[NODE] = amp
        out[f"stim{amp}"] = {**EVO0, "ext_exc_current": e}
    params, keep = als_change(2)
    assert (keep == 1).all()  # step 2 weakens no connections, so no Cmat change is needed
    out["als2"] = {**EVO0, **params}
    return out


COND = conditions()
NAMES = {"healthy": "stim0.0", "+0.5": "stim0.5", "+1.0": "stim1.0", "ALS2": "als2"}


def welch(x):
    f, p = signal.welch(x, fs=FS, nperseg=int(2 * FS), axis=-1)
    band = (f >= 1) & (f <= 40)
    return f[band], p[..., band]


def burst_starts(r, up=10.0, down=5.0):
    out = []
    for row in r:
        starts, armed = [], True
        for i in range(1, len(row)):
            if armed and row[i] >= up > row[i - 1]:
                starts.append(i); armed = False
            elif not armed and row[i] < down:
                armed = True
        out.append(np.array(starts, dtype=np.int64))
    return out


def job(args):
    name, dur, seed = args
    params = COND[name]
    out = f"b2f/{run_key(params=params, seed=seed, duration=dur, skip=SKIP, v='b2f-2')}.npy"
    if not os.path.exists(out):
        m = make_model(Dataset("hcp"), seed=seed)
        m.params.update(params, duration=dur)
        m.run()
        r = m.output[:, int(SKIP / DT):]
        w8 = r[:, :W8]
        res = {"p8": welch(w8), "starts8": burst_starts(w8), "above10": (w8 > 10).mean(axis=1)}
        if dur == 30_000:
            res["p28"] = welch(r)
            res["p_sub"] = [welch(r[:, k * W8:(k + 1) * W8]) for k in range(3)]
        save_atomic(out, np.array(res, dtype=object))
    return args, np.load(out, allow_pickle=True).item()


def peak(fp):
    f, p = fp
    return f[np.argmax(p, axis=-1)]


def f4(x):
    return np.array([len(s) for s in x["starts8"]]) / 8.0


def f5(x):
    return np.array([1000 / (np.median(np.diff(s)) * DT) if len(s) > 1 else np.nan for s in x["starts8"]])


MEASURES = {"F1": (10_000, lambda x: peak(x["p8"])), "F2": (30_000, lambda x: peak(x["p28"])),
            "F4": (10_000, f4), "F5": (10_000, f5)}

if __name__ == "__main__":
    os.makedirs("b2f", exist_ok=True)
    jobs = [(n, d, s) for n in COND for d in DURS for s in SEEDS]
    with Pool(worker_count(JOB_GB, len(jobs))) as p:
        r = dict(p.imap_unordered(job, sorted(jobs, key=lambda j: -j[1])))  # long runs first

    above = np.mean([r[(NAMES["+1.0"], 10_000, s)]["above10"][NODE] for s in SEEDS])
    print(f"node 0 time above 10 Hz at +1.0: {above:.3f} (F4/F5 rate-confounded if > 0.5)")
    passed = {}
    for fname, (dur, fn) in MEASURES.items():
        v = {c: np.stack([fn(r[(NAMES[c], dur, s)]) for s in SEEDS]) for c in NAMES}  # (seeds, 80)
        s1 = all(np.isfinite(x).all() for x in v.values())
        frac = {}
        for c in ("healthy", "+1.0", "ALS2"):
            sd, med = np.nanstd(v[c], axis=0, ddof=1), np.nanmedian(v[c])
            frac[c] = float(((sd <= 1.0) & (sd <= 0.1 * med)).mean())
        s2 = all(x >= 0.8 for x in frac.values())
        d = v["+1.0"][:, NODE] - v["healthy"][:, NODE]
        mu, se = np.nanmean(d), np.nanstd(d, ddof=1) / np.sqrt(len(d))
        confounded = fname in ("F4", "F5") and above > 0.5
        s3 = abs(mu) > 3 * se and not confounded
        s4 = abs(mu) > 2 * np.nanstd(v["healthy"][:, NODE], ddof=1)
        node = {c: np.nanmean(v[c][:, NODE]) for c in ("healthy", "+0.5", "+1.0")}
        s5 = min(node["healthy"], node["+1.0"]) < node["+0.5"] < max(node["healthy"], node["+1.0"])
        passed[fname] = bool(s1 and s2 and s3 and s4 and s5)
        print(f"{fname}: medians " + "  ".join(f"{c} {np.nanmedian(v[c]):.2f}" for c in NAMES)
              + f"\n    S1 {s1}  S2 stable regions " + " ".join(f"{c} {x:.2f}" for c, x in frac.items()) + f" {s2}"
              + f"  S3 node0 +1.0 {mu:+.2f} SE {se:.2f}{' CONFOUNDED' if confounded else ''} {s3}  S4 {s4}"
              + f"  S5 {s5} (node0 {node['healthy']:.2f}/{node['+0.5']:.2f}/{node['+1.0']:.2f})"
              + f"  => {'PASS' if passed[fname] else 'FAIL'}")
    choice = next((f for f in ("F1", "F2", "F4", "F5") if passed[f]), None)  # pre-registered order
    print(f"choice: {choice or 'none: drop the number, show the PSD curve only, remove the 9-per-second wording'}")

    # Diagnostic: does the peak hop within a run, or is it set by the seed?
    sub = np.stack([np.stack([peak(w) for w in r[("stim0.0", 30_000, s)]["p_sub"]]) for s in SEEDS])  # (seeds, 3, 80)
    within = np.median(sub.std(axis=1, ddof=1).mean(axis=0))
    between = np.median(sub[:, 0].std(axis=0, ddof=1))
    ratio = within / between if between > 0 else float("nan")
    kind = "hops within a run" if ratio >= 0.7 else "set by the seed" if ratio <= 0.3 else "mixed"
    h8 = np.stack([peak(r[("stim0.0", 10_000, s)]["p8"]) for s in SEEDS]).ravel()
    print(f"diagnostic: within-run SD {within:.2f} Hz, between-seed SD {between:.2f} Hz, ratio {ratio:.2f} => {kind}; "
          f"healthy 8 s F1 counts <6: {(h8 < 6).sum()}  6-11: {((h8 >= 6) & (h8 <= 11)).sum()}  >11: {(h8 > 11).sum()}")
