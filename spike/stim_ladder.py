"""B-16 / ADR 0008: the weakest iTBS strength the model reliably responds to.

PRE-REGISTERED (written before any of this data existed). Draft 1 was reviewed by the advisor on 2026-12-11 before
any run; this is draft 2 with the review's changes. Nothing has run.

Waveform (ADR 0008): one iTBS train into one target region, extra excitatory input (`ext_exc_current`). Bursts of
3 pulses at 50 Hz (onsets 0, 20 and 40 ms into the burst), one burst every 200 ms, 10 bursts, onsets 4000-5800 ms
of a 10 s run. Each pulse lasts 1 ms (5 steps at dt 0.2 ms), a labelled simplification. Peak amplitude = level x
the baseline's `mue_ext_mean` (0.1557 mV/ms), level in {1, 2, 4, 8, 12.8}; 12.8 is 1.99 mV/ms, inside the
stimulation sweep's tested range.
Timing, measured on neurolib 0.6.2 (draft 2 had it one step wrong; the landing check caught it before any run):
output index j is at time (j + 1) x dt (`m.t` starts at dt), and input index i first changes output index
i - startind + 1, where startind = max delay + 1 = 21 steps here. A too-short input is tiled and right-aligned by
neurolib, so the input is built at full length (startind + steps) and each pulse meant for time t is written at
index startind + round(t / dt) - 2. `landing_check()` measures this on a short run before any ladder run.

Runs: healthy evo0, seeds 0-4, targets Precentral_L (0) and Precentral_R (1), plus one no-stimulation control per
seed (shared by both targets). The raw rates of both targets are cached; every measure is computed below.
Measures, for the target region, each as condition minus the paired control (same seed):
- E evoked: for each burst onset t_b, the mean rate over output times (t_b, t_b + 60] ms; averaged over 10 bursts.
- after: the mean rate over 8.0-10.0 s.
- (information only) the mean rate over 4.0-6.0 s.
A level PASSES if, at BOTH targets:
- D detected: mean E > max(3 x SE, 0.07 Hz), the rate noise floor (B-1 seed SD of a node's mean rate).
- S settles: |mean after| < max(3 x SE, 0.07 Hz). A change still present 2 s after the train is a runaway, not an
  after-effect: the model has no plasticity.
- F finite: every rate is finite.
Choice: the lowest level that passes, provided every higher level also passes (a fluke pass low on the ladder is
not used). Pre-registered fallback: if no level qualifies at 1 ms pulses, the same ladder runs once at 5 ms pulses
(25 steps; still inside the 20 ms pulse spacing), labelled as a further simplification. If that also fails,
TMS-style does not ship in v0.1, and the owner decides.
The level is fixed from these healthy runs only and is never retuned after ALS stimulation runs (B-6).
Results are cached per run under stim_ladder/ by sim.run_key; rerunning resumes."""
import os
from multiprocessing import Pool
import numpy as np
from neurolib.utils.loadData import Dataset
from sim import EVO0, run_key, make_model, save_atomic, worker_count

SEEDS = range(5)
TARGETS = (0, 1)
LEVELS = (1, 2, 4, 8, 12.8)
WIDTHS_MS = (1.0, 5.0)  # the second is the pre-registered fallback
DUR, DT = 10_000, EVO0["dt"]
STEPS = int(DUR / DT)
TRAIN = dict(start_ms=4000, bursts=10, burst_every_ms=200, pulses=3, pulse_every_ms=20)
ONSETS_MS = [TRAIN["start_ms"] + b * TRAIN["burst_every_ms"] for b in range(TRAIN["bursts"])]
EVOKED_MS, AFTER_MS, DURING_MS = 60, (8000, 10000), (4000, 6000)
FLOOR = 0.07  # Hz, B-1 seed SD of a node's mean rate (FINDINGS "rate noise floor")
JOB_GB = 0.3  # shortcut: same 10 s run as stim_sweep.py; not measured; measure the peak in B-7


def itbs(node, amp, width_ms, startind, steps=STEPS):
    """(80, startind + steps) input: the ADR 0008 iTBS train into one node, each pulse landing at its output time."""
    e = np.zeros((80, startind + steps))
    w = int(round(width_ms / DT))
    for t0 in ONSETS_MS:
        for p in range(TRAIN["pulses"]):
            i = startind + int(round((t0 + p * TRAIN["pulse_every_ms"]) / DT)) - 2
            e[node, i:i + w] = amp
    return e


def landing_check():
    """Measured, not assumed: a pulse meant for output time t first changes the output at time t."""
    ds, dur = Dataset("hcp"), 200
    runs = []
    for with_pulse in (False, True):
        m = make_model(ds, seed=0); m.params.update(EVO0, duration=dur)
        if with_pulse:
            startind = m.getMaxDelay() + 1
            e = np.zeros((80, startind + int(dur / DT)))
            e[0, startind + int(round(100 / DT)) - 2] = 5.0  # meant for output time 100.0 ms
            m.params["ext_exc_current"] = e
        m.run(); runs.append(m.output[0])
    j = np.flatnonzero(runs[0] != runs[1])[0]
    assert abs((j + 1) * DT - 100.0) < 1e-9, f"pulse landed at {(j + 1) * DT} ms, meant for 100.0 ms"


def job(args):
    width, node, level, seed = args  # level 0 = no-stimulation control (node and width ignored)
    out = f"stim_ladder/{run_key(params=EVO0, train=TRAIN, width=width, node=node, level=level, seed=seed, duration=DUR)}.npy"
    if not os.path.exists(out):
        m = make_model(Dataset("hcp"), seed=seed)
        m.params.update(EVO0, duration=DUR)
        if level:
            m.params["ext_exc_current"] = itbs(node, level * EVO0["mue_ext_mean"], width, m.getMaxDelay() + 1)
        m.run()
        save_atomic(out, m.output[list(TARGETS)].astype(np.float32))
    return args, np.load(out)


def out_slice(ms):  # output index j holds time (j + 1) x dt; ms is a half-open (start, end] window
    return slice(int(round(ms[0] / DT)), int(round(ms[1] / DT)))


def measures(r):
    """r: (2, STEPS) rates of the two targets -> per target E, after, during."""
    e = np.mean([r[:, out_slice((t, t + EVOKED_MS))].mean(axis=1) for t in ONSETS_MS], axis=0)
    return {"E": e, "after": r[:, out_slice(AFTER_MS)].mean(axis=1), "during": r[:, out_slice(DURING_MS)].mean(axis=1),
            "finite": bool(np.isfinite(r).all())}


def ladder(r, width):
    ctrl = {s: measures(r[(0.0, 0, 0, s)]) for s in SEEDS}
    passes = {}
    for lv in LEVELS:
        ok, parts = True, []
        for k, n in enumerate(TARGETS):
            runs = [measures(r[(width, n, lv, s)]) for s in SEEDS]
            diff = {q: np.array([x[q][k] - ctrl[s][q][k] for s, x in zip(SEEDS, runs)]) for q in ("E", "after", "during")}
            se = {q: v.std(ddof=1) / np.sqrt(len(v)) for q, v in diff.items()}
            d = diff["E"].mean() > max(3 * se["E"], FLOOR)
            s_ = abs(diff["after"].mean()) < max(3 * se["after"], FLOOR)
            f = all(x["finite"] for x in runs)
            other = np.mean([x["E"][1 - k] - ctrl[s]["E"][1 - k] for s, x in zip(SEEDS, runs)])
            ok &= d and s_ and f
            parts.append(f"node {n}: E {diff['E'].mean():+.3f} Hz SE {se['E']:.3f} D {d}; after {diff['after'].mean():+.3f} "
                         f"SE {se['after']:.3f} S {s_}; F {f}; info: 4-6 s mean {diff['during'].mean():+.3f}, other region E {other:+.3f}")
        passes[lv] = ok
        print(f"width {width} ms, level {lv:>4} ({lv * EVO0['mue_ext_mean']:.3f} mV/ms): {'PASS' if ok else 'FAIL'}\n    "
              + "\n    ".join(parts))
    return next((lv for i, lv in enumerate(LEVELS) if all(passes[x] for x in LEVELS[i:])), None)


if __name__ == "__main__":
    landing_check()
    print("landing check: pulses land at their intended output times")
    os.makedirs("stim_ladder", exist_ok=True)
    controls = [(0.0, 0, 0, s) for s in SEEDS]
    choice = None
    for width in WIDTHS_MS:
        jobs = controls + [(width, n, lv, s) for n in TARGETS for lv in LEVELS for s in SEEDS]
        with Pool(worker_count(JOB_GB, len(jobs))) as p:
            r = dict(p.imap_unordered(job, jobs))
        lv = ladder(r, width)
        if lv is not None:
            choice = (width, lv)
            break
        print(f"no level qualifies at {width} ms pulses")
    print("chosen: " + (f"{choice[0]} ms pulses, level {choice[1]} ({choice[1] * EVO0['mue_ext_mean']:.3f} mV/ms)"
                        if choice else "none: TMS-style does not ship in v0.1; owner decides"))
