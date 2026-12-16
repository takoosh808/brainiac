"""B-2 open items: choose the `global_sync` measure and the `timeseries` downsampling step (doc 05 section 9, item 1).

PRE-REGISTERED (written before any of this data existed). Draft 1 was reviewed by the advisor on 2026-12-11, before
any run; this is draft 2 with all the changes from that review. Nothing has run.

Runs: evo0 (content/presets.yaml), 10 s at dt 0.2 ms, first 2 s dropped (the same window as region_activity),
seeds 0-4. Conditions: coupling Ke_gl x {1.0, 0.75, 0.5}, and ALS steps 1-5.
Diagnostics reported per condition: mean rate, f0, peak-to-median power of the region-mean PSD, and the median
fraction of time above 10 Hz, so a drop caused by the rhythm fading (not by regions drifting apart) is visible.

global_sync candidates, each a number in [0, 1]:
- G1 neurolib `functions.kuramoto` (peak-based phases) on excitatory rates, time mean. Peak distance 50 ms
  (so at most 20 Hz), prominence 5 Hz (neurolib's default). neurolib's bare-0 fallback becomes NaN.
- G2 Hilbert Kuramoto order parameter. f0 = peak (1-40 Hz) of the mean over regions of each region's Welch PSD
  (2 s windows). Each region's rate is band-passed f0 +/- 2 Hz (Butterworth order 4, zero phase), phase from the
  Hilbert transform, R(t) = |mean over regions of exp(i phase)|, time mean with 0.5 s trimmed from each end.
- G3 mean Pearson correlation over all region pairs of rates block-averaged to 1 ms, clipped at 0.
A candidate PASSES if all hold (A0 is the main validity test; A2-A3 are secondary, because lowering Ke_gl also
lowers each node's drive and can fade the rhythm itself):
- A0 specific: per run, a surrogate shifts each region circularly by its own random lag (1 s to window - 1 s,
  generator seeded by the run seed). That keeps each region's spectrum and breaks the timing between regions.
  Real minus surrogate, paired by run, over the 5 evo0 seeds, is > 0 and > 3 x SE. The surrogate mean is the
  reported floor.
- A1 defined: finite and in [0, 1] for every run.
- A2 Ke_gl x0.5 reduces the measure: x0.5 minus x1.0, paired by seed, is negative with |mean| > 3 x SE.
- A3 graded: the x0.75 mean lies between the x1.0 and x0.5 means.
- A4 visible in one run: |A2 effect| > 2 x the seed SD at x1.0 (the grid shows one run per point).
Choice: G2 if it passes (a standard synchrony measure with a plain reading, "how in step the rhythms are"),
else G3, else G1. If none passes, no global_sync ships and doc 05 drops the field. ALS steps: information only.

timeseries downsampling candidates: dt_ms in {1, 2, 5, 10, 20}, each by (a) zero-phase anti-aliased decimation
(scipy.signal.decimate, FIR, in stages of at most 10) and (b) block mean. Every condition and seed above counts.
A step PASSES if all hold:
- D1 rhythm kept: the dominant frequency (Welch 2 s windows, 1-40 Hz) of the downsampled signal is within 0.5 Hz
  of the full-resolution one in at least 95% of region-runs.
- D2 shape kept: the downsampled signal, linearly interpolated back to full resolution (it is drawn as a line),
  has Pearson r >= 0.9 with the full-resolution signal in every region-run.
- D3 bursts kept: the median over region-runs of (downsampled max / full-resolution max) >= 0.8. Bursts last about
  6 ms per cycle, so coarse steps are expected to fail here.
- D4 no negative rates: the minimum is >= 0 in every region-run. A step that fails only D4 may ship clipped at 0,
  and that is disclosed.
Choice: the coarsest dt_ms that passes (smallest shards). At the same step, a method that needs no clipping
beats one that does; otherwise method (a) over (b).
Size, reported for the chosen step: JSON bytes of `timeseries` + `psd` (141 bins: 0-70 Hz at 0.5 Hz) for 2 and 80
regions, x 42 grid points. Stimulation points are not tested here: their amplitudes have no source yet (B-6).
Results are cached per run under b2/ by sim.run_key; rerunning resumes."""
import os
from multiprocessing import Pool
import numpy as np
from scipy import signal
from neurolib.utils.loadData import Dataset
import neurolib.utils.functions as func
from sim import EVO0, run_key, make_model, save_atomic, worker_count, als_change, apply_keep

SEEDS = range(5)
DUR, SKIP, DT = 10_000, 2_000, EVO0["dt"]
FS = 1000 / DT  # samples per second
COUPLING = (1.0, 0.75, 0.5)
ALS_STEPS = (1, 2, 3, 4, 5)
STEPS_MS = (1, 2, 5, 10, 20)
PSD_BINS = 141
JOB_GB = 0.6  # shortcut: full-resolution rates are 80 x 40,000 float64 = 26 MB; not measured, generous; measure the peak in B-7


def conditions():
    out = {f"Ke{c}": ({**EVO0, "Ke_gl": EVO0["Ke_gl"] * c}, None) for c in COUPLING}
    for k in ALS_STEPS:
        params, keep = als_change(k)
        out[f"als{k}"] = ({**EVO0, **params}, keep)
    return out


COND = conditions()


def welch(x, fs=FS):
    return signal.welch(x, fs=fs, nperseg=int(2 * fs), axis=-1)


def peak(f, p, lo=1.0, hi=40.0):
    band = (f >= lo) & (f <= hi)
    return f[band][np.argmax(p[..., band], axis=-1)]


def g1(r):
    k = func.kuramoto(r, distance=int(50 / DT), prominence=5)
    return float(np.mean(k)) if np.ndim(k) else float("nan")  # neurolib returns a bare 0 when a region has <2 peaks


def g2(r):
    f, p = welch(r)
    f0 = float(peak(f, p.mean(axis=0)))
    sos = signal.butter(4, [max(f0 - 2, 1.0), f0 + 2], btype="band", fs=FS, output="sos")
    phase = np.angle(signal.hilbert(signal.sosfiltfilt(sos, r, axis=1), axis=1))
    trim = int(0.5 * FS)
    return float(np.abs(np.exp(1j * phase).mean(axis=0))[trim:-trim].mean()), f0


def block_mean(r, step_ms):
    n = int(round(step_ms / DT))
    t = r.shape[1] // n * n
    return r[:, :t].reshape(r.shape[0], -1, n).mean(axis=2)


def g3(r):
    c = np.corrcoef(block_mean(r, 1))
    return float(max(0.0, c[np.triu_indices(len(c), 1)].mean()))


def surrogate(r, seed):
    rng = np.random.default_rng(seed)
    lags = rng.integers(int(FS), r.shape[1] - int(FS), size=len(r))
    return np.stack([np.roll(x, k) for x, k in zip(r, lags)])


def decimate(r, step_ms):
    n, out = int(round(step_ms / DT)), r
    while n > 1:  # stages of at most 10, as scipy recommends
        q = next(q for q in range(min(n, 10), 1, -1) if n % q == 0)
        out, n = signal.decimate(out, q, ftype="fir", zero_phase=True, axis=1), n // q
    return out


def downsample_scores(r):
    """(step, method) -> rows: peak-frequency error (Hz), r vs full resolution, max ratio, minimum value."""
    f_full = peak(*welch(r))
    full_idx = np.arange(r.shape[1])
    scores = {}
    for step in STEPS_MS:
        n = int(round(step / DT))
        for method in ("decimate", "block"):
            d = decimate(r, step) if method == "decimate" else block_mean(r, step)
            idx = np.arange(d.shape[1]) * n + (0 if method == "decimate" else (n - 1) / 2)  # sample times
            ferr = np.abs(peak(*welch(d, fs=1000 / step), hi=min(40.0, 500 / step - 1)) - f_full)
            corr = np.array([np.corrcoef(np.interp(full_idx, idx, a), b)[0, 1] for a, b in zip(d, r)])
            scores[(step, method)] = np.stack([ferr, corr, d.max(axis=1) / r.max(axis=1), d.min(axis=1)])
    return scores


def job(args):
    name, seed = args
    params, keep = COND[name]
    out = f"b2/{run_key(params=params, keep=keep, seed=seed, duration=DUR, skip=SKIP, v='b2-2')}.npy"
    if not os.path.exists(out):
        ds = Dataset("hcp")
        m = make_model(ds, None if keep is None else apply_keep(ds.Cmat, keep), seed=seed)
        m.params.update(params, duration=DUR)
        m.run()
        r = m.output[:, int(SKIP / DT):]
        s = surrogate(r, seed)
        g2r, f0 = g2(r)
        f, p = welch(r)
        pm = p.mean(axis=0)[(f >= 1) & (f <= 40)]
        res = {"g1": g1(r), "g2": g2r, "g3": g3(r), "g1s": g1(s), "g2s": g2(s)[0], "g3s": g3(s), "f0": f0,
               "rate": float(r.mean()), "peak_median": float(pm.max() / np.median(pm)),
               "above10": float(np.median((r > 10).mean(axis=1))), "down": downsample_scores(r)}
        save_atomic(out, np.array(res, dtype=object))
    return args, np.load(out, allow_pickle=True).item()


def paired(r, a, b, key_a, key_b=None):
    d = np.array([r[(a, s)][key_a] - r[(b, s)][key_b or key_a] for s in SEEDS])
    return d.mean(), d.std(ddof=1) / np.sqrt(len(d))


if __name__ == "__main__":
    os.makedirs("b2", exist_ok=True)
    jobs = [(n, s) for n in COND for s in SEEDS]
    with Pool(worker_count(JOB_GB, len(jobs))) as p:
        r = dict(p.imap_unordered(job, jobs))

    print("diagnostics (mean over seeds)")
    for n in COND:
        v = {k: np.mean([r[(n, s)][k] for s in SEEDS]) for k in ("rate", "f0", "peak_median", "above10")}
        print(f"  {n:6s} rate {v['rate']:.3f} Hz  f0 {v['f0']:.1f} Hz  peak/median power {v['peak_median']:.0f}  "
              f"time above 10 Hz {v['above10']:.3f}")

    print("\nglobal_sync candidates (mean over seeds; seed SD in brackets)")
    passed = {}
    for g in ("g1", "g2", "g3"):
        vals = {n: np.array([r[(n, s)][g] for s in SEEDS]) for n in COND}
        sur = np.array([r[("Ke1.0", s)][g + "s"] for s in SEEDS])
        a0_mu, a0_se = paired(r, "Ke1.0", "Ke1.0", g, g + "s")
        a0 = a0_mu > 0 and a0_mu > 3 * a0_se
        a1 = all(np.isfinite(v).all() and (0 <= v).all() and (v <= 1).all() for v in vals.values())
        mu, se = paired(r, "Ke0.5", "Ke1.0", g)
        a2 = mu < 0 and abs(mu) > 3 * se
        m = {c: vals[f"Ke{c}"].mean() for c in COUPLING}
        a3 = min(m[1.0], m[0.5]) < m[0.75] < max(m[1.0], m[0.5])
        a4 = abs(mu) > 2 * vals["Ke1.0"].std(ddof=1)
        passed[g] = bool(a0 and a1 and a2 and a3 and a4)
        print(f"{g}: " + "  ".join(f"{n} {v.mean():.3f} ({v.std(ddof=1):.3f})" for n, v in vals.items()))
        print(f"    A0 real-surrogate {a0_mu:+.4f} SE {a0_se:.4f} floor {np.nanmean(sur):.3f} {a0}  A1 defined {a1}  "
              f"A2 Ke x0.5 {mu:+.4f} SE {se:.4f} {a2}  A3 graded {a3}  A4 one-run {a4}  "
              f"=> {'PASS' if passed[g] else 'FAIL'}")
    choice = next((g for g in ("g2", "g3", "g1") if passed[g]), None)  # pre-registered order
    print(f"global_sync choice: {choice or 'none: drop the field'}")

    print(f"\ntimeseries downsampling ({len(COND)} conditions x {len(SEEDS)} seeds x 80 regions)")
    best = None
    for step in STEPS_MS:
        for method in ("decimate", "block"):
            sc = np.concatenate([r[k]["down"][(step, method)] for k in jobs], axis=1)
            d1, d2, d3, d4 = (sc[0] <= 0.5).mean(), sc[1].min(), np.median(sc[2]), sc[3].min()
            ok = d1 >= 0.95 and d2 >= 0.9 and d3 >= 0.8
            print(f"dt {step:2d} ms {method:8s}  D1 {d1:.3f}  D2 min r {d2:.3f}  D3 median max ratio {d3:.3f}  "
                  f"D4 min {d4:+.3f}  {'PASS' if ok and d4 >= 0 else 'PASS if clipped at 0' if ok else 'FAIL'}")
            if ok and (best is None or step > best[0] or (step == best[0] and best[2] < 0 <= d4)):
                best = (step, method, d4)
    if best:
        n = int(8000 / best[0])
        per_region = len(f"{0.1234:.4g}, ") * (n + PSD_BINS)  # 4 significant digits in JSON
        print(f"\nchosen: dt {best[0]} ms by {best[1]}{' (clipped at 0, disclosed)' if best[2] < 0 else ''}; "
              f"{n} samples per region; ~{per_region * 2 / 1e3:.0f} KB per point for 2 regions, "
              f"~{per_region * 80 / 1e6:.2f} MB for 80; x 42 points: {per_region * 2 * 42 / 1e6:.2f} MB / "
              f"{per_region * 80 * 42 / 1e6:.1f} MB")
    else:
        print("\nno step passes: report to the owner")
