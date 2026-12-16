"""B-1 step 9: do lesion / ALS FC signatures beat seed noise? (ADR 0006, advisor review 2 Q3)

PRE-REGISTERED (written before any lesion/ALS data existed):
- FC per condition = Fisher-z mean over seeds 0-5, back-transformed. Individual pairs are never tested.
- Summaries: lesion0 = mean FC of node 0 to all other nodes (expected: drop).
  als_spike = within-precentral FC (nodes 0-1) and precentral-to-rest mean FC (direction not predicted: two-sided).
- Null: all 6/6 splits of 12 healthy seeds (evo0 s0-s11); null stat = summary(half A) - summary(half B).
- Pass: lesion effect (healthy - lesion) > null 95th percentile; ALS |effect| > null 95th percentile of |diff|.
- Also reported: SD of per-seed differences paired by seed vs unpaired, to see whether pairing helps over 5 min.
ADDED AFTER THE FIRST RESULTS WERE SEEN (advisor review 3, 2026-12-10), both only make the test stricter or correct it:
- Bug fix: the null used only the 462 splits containing seed 0, always as A - B. It now uses both signs (924 ordered splits).
- ALS has two summaries, and passes if either does, so each uses the Bonferroni 97.5th percentile of |null|.
- The condition is compared with healthy seeds 0-5, the same seeds it was run with (paired).
PRE-REGISTERED for als_step5 (B-3 draft preset, step 5), written before its data existed (advisor review 2026-12-10):
- Same two ALS summaries; predicted direction: drop for both. Pass if either summary's healthy-minus-condition
  drop exceeds the Bonferroni 97.5th percentile of |null|.
PRE-REGISTERED for ALS v2 (advisor review of ADR 0007, 2026-12-10), written before any v2 data existed:
- Step-5 precentral FC drops are SANITY CHECKS (weakening precentral edges mechanically lowers their FC).
- SPILLOVER, a test with no guaranteed outcome: at step 3 (only stage I weakened), mean FC among the regions NOT weakened at
  step 3 that belong to stages II and III, all pairs within that set. Two-sided; pass if |healthy - step3| exceeds
  the 97.5th percentile of |null|. Reported either way; the tutor may describe network spillover only if it passes."""
import itertools
import numpy as np
from sim import PRECENTRAL, ALS, ALS_STAGES
from fit_check import fc_path

REST = [i for i in range(80) if i not in PRECENTRAL]
# Pre-registered: stage II and III regions NOT weakened at step 3. Derived, so a preset edit cannot slip a weakened
# region into the spillover set (code review).
_WEAK3 = {i for sid in ALS["mechanism"]["steps"][3]["weakened_stages"] for i in ALS_STAGES[sid]}
SPILL = [i for i in ALS_STAGES["II"] + ALS_STAGES["III"] if i not in _WEAK3]
assert SPILL, "no unweakened stage II/III regions at step 3: the spillover test is undefined"
SPILL_PAIRS = np.triu_indices(len(SPILL), 1)
OTHERS0 = list(range(1, 80))


def load(name, seeds):
    return [np.load(fc_path(name, s)) for s in seeds]


def zmean(fcs):
    return np.tanh(np.mean([np.arctanh(np.clip(f, -0.999999, 0.999999)) for f in fcs], axis=0))


SUMMARIES = {
    "lesion0: node0 mean FC": (lambda F: F[0, OTHERS0].mean(), "lesion0", "drop"),
    "als: within precentral": (lambda F: F[PRECENTRAL[0], PRECENTRAL[1]], "als_spike", "two-sided"),
    "als: precentral-to-rest": (lambda F: F[np.ix_(PRECENTRAL, REST)].mean(), "als_spike", "two-sided"),
    "sanity step5: within prec": (lambda F: F[PRECENTRAL[0], PRECENTRAL[1]], "als_step5", "drop-bonferroni"),
    "sanity step5: prec-rest": (lambda F: F[np.ix_(PRECENTRAL, REST)].mean(), "als_step5", "drop-bonferroni"),
    "SPILLOVER step3: II+III": (lambda F: F[np.ix_(SPILL, SPILL)][SPILL_PAIRS].mean(), "als_step3", "two-sided"),
}

healthy = load("evo0", range(12))
splits = [c for c in itertools.combinations(range(12), 6) if 0 in c]  # each split once (A contains seed 0)
for label, (S, cond, kind) in SUMMARIES.items():
    null = np.array([S(zmean([healthy[i] for i in a])) - S(zmean([healthy[i] for i in range(12) if i not in a]))
                     for a in splits])
    null = np.concatenate([null, -null])  # both orders of each split: 924 ordered splits
    h6, x6 = healthy[:6], load(cond, range(6))
    eff = S(zmean(h6)) - S(zmean(x6))  # healthy minus condition
    thr = np.percentile(null, 95) if kind == "drop" else np.percentile(np.abs(null), 97.5)
    ok = (abs(eff) if kind == "two-sided" else eff) > thr
    paired = np.std([S(x) - S(h) for x, h in zip(x6, h6)], ddof=1)
    unpaired = np.std([S(x6[i]) - S(h6[j]) for i in range(6) for j in range(6) if i != j], ddof=1)
    print(f"{label:26} effect(healthy-cond) {eff:+.4f}  null95 {thr:.4f}  {'PASS' if ok else 'FAIL'}  "
          f"per-seed diff SD paired {paired:.4f} vs unpaired {unpaired:.4f}")
