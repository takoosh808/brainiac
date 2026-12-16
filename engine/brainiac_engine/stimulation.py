"""Everything a run needs as input: the severity change plus the TMS pulse train (ADR 0008, B-6).

run_inputs is the only public way to get a run's inputs. Callers pass `startind` (neurolib's max delay + 1) and `steps`
because only the model knows them; nothing else about pulse timing leaks out of this module.
"""
from dataclasses import dataclass
import numpy as np
from .presets import N, model_change
from .regions import indices

# neurolib: input index i first changes output time (i - startind + 2) * dt, measured in tests/test_pulse_landing.py.
LAND_OFFSET = 2


@dataclass(frozen=True)
class RunInputs:
    ext_exc_current: np.ndarray  # (N, 1) without stimulation; (N, startind + steps) with it
    ext_inh_current: np.ndarray  # (N, 1)
    keep: np.ndarray             # (N,), a connection W_ij is multiplied by keep_i * keep_j


def run_inputs(p: dict, step: int, stim: str, target: str | None, baseline: dict, startind: int, steps: int) -> RunInputs:
    stim_values, target_values = p["axes"][1]["values"], p["axes"][2]["values"]
    if stim not in stim_values:
        raise ValueError(f"stim {stim!r} is not in {stim_values}")
    c = model_change(p, step, baseline)
    if stim == "none":
        if target is not None:
            raise ValueError("a target is only valid with stim 'tms'")
        return RunInputs(c.ext_exc_current, c.ext_inh_current, c.keep)
    if target not in target_values:
        raise ValueError(f"target {target!r} is not in {target_values}")
    return _with_pulses(p, c, target, baseline, startind, steps)


def probe_inputs(p: dict, step: int, target: str, baseline: dict, startind: int, steps: int) -> RunInputs:
    """Inputs for a probe run on any region (ADR 0011). The shipped grid goes through run_inputs, which keeps its axis check."""
    return _with_pulses(p, model_change(p, step, baseline), target, baseline, startind, steps)


def _with_pulses(p: dict, c, target: str, baseline: dict, startind: int, steps: int) -> RunInputs:
    w = p["stimulation"]["tms"]
    dt, node = baseline["params"]["dt"], indices([target])[0]
    width = int(round(w["pulse_width_ms"] / dt))
    exc = np.zeros((N, startind + steps)) + c.ext_exc_current  # the static ALS drive, then the pulses on top
    for t in _pulse_times_ms(w):
        i = startind + int(round(t / dt)) - LAND_OFFSET
        if i + width > startind + steps:
            raise ValueError(f"the pulse train does not fit in {steps} steps")
        exc[node, i:i + width] += w["amplitude_x_mue"] * baseline["params"]["mue_ext_mean"]
    return RunInputs(exc, c.ext_inh_current, c.keep)


def evoked_window_rate(rate: np.ndarray, p: dict, dt: float) -> np.ndarray:
    """rate: the full, untrimmed output (N, steps); index j holds time (j + 1) * dt from run start.
    Mean over output times (onset, onset + evoked_window_ms] of every burst onset, in Hz, one value per region."""
    w = p["stimulation"]["tms"]
    windows = []
    for onset in _onsets_ms(w):
        lo, hi = int(round(onset / dt)), int(round((onset + w["evoked_window_ms"]) / dt))
        if hi > rate.shape[1]:
            raise ValueError(f"the window after {onset} ms runs past the {rate.shape[1] * dt} ms run")
        windows.append(rate[:, lo:hi].mean(axis=1))
    return np.mean(windows, axis=0)


def _onsets_ms(w: dict) -> list[float]:
    return [w["start_ms"] + b * w["burst_every_ms"] for b in range(w["bursts"])]


def _pulse_times_ms(w: dict) -> list[float]:
    return [o + k * w["pulse_every_ms"] for o in _onsets_ms(w) for k in range(w["pulses_per_burst"])]
