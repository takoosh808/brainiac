"""Result metrics from a rate array (doc 05 sections 3 and 9; B-2 pre-registered choices, spike/FINDINGS.md).

Every function takes the rate after the 2 s warm-up (N regions, samples at dt ms), except where noted.
"""
import numpy as np
from scipy import signal

BURST_UP, BURST_DOWN = 10.0, 5.0  # Hz: a burst starts at a rise past UP and re-arms after a fall below DOWN


def region_activity(rate: np.ndarray) -> np.ndarray:
    """Mean excitatory rate per region, Hz."""
    return rate.mean(axis=1)


def burst_rate_per_s(rate: np.ndarray, dt: float) -> np.ndarray:
    """Bursts per second per region (B-2: replaces the unstable dominant frequency)."""
    seconds = rate.shape[1] * dt / 1000
    out = np.zeros(rate.shape[0])
    for i, row in enumerate(rate):
        count, armed = 0, True
        for a, b in zip(row[:-1], row[1:]):
            if armed and b >= BURST_UP > a:
                count += 1; armed = False
            elif not armed and b < BURST_DOWN:
                armed = True
        out[i] = count / seconds
    return out


def block_mean(rate: np.ndarray, step_ms: float, dt: float) -> np.ndarray:
    n = int(round(step_ms / dt))
    t = rate.shape[1] // n * n
    return rate[:, :t].reshape(rate.shape[0], -1, n).mean(axis=2)


def global_sync(rate: np.ndarray, dt: float) -> float:
    """Mean correlation over all region pairs of 1 ms block means; the mean is clipped at 0 (B-2, G3)."""
    c = np.corrcoef(block_mean(rate, 1, dt))
    return float(max(0.0, c[np.triu_indices(len(c), 1)].mean()))


def psd(rate: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Welch power spectrum, 2 s windows, 0 to 70 Hz at 0.5 Hz (141 bins)."""
    fs = 1000 / dt
    f, p = signal.welch(rate, fs=fs, nperseg=int(2 * fs), axis=-1)
    keep = f <= 70.0 + 1e-9
    return f[keep], p[:, keep]
