"""Query-conditioned waveform prototypes from a single native recording."""

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.ndimage import median_filter
from src.arr import unit
from src.nqr_features import FIELDS as BASE

METRICS = "fit slope tail affinity support rhythm spread".split()
EXTRA = [f"{label}_{n}" for label in ("v", "n", "peer") for n in METRICS]
FIELDS = BASE + EXTRA


def retrieve(signal, fs, p, pred):
    if fs <= 80 or len(pred) != len(p) or (np.diff(p) <= 0).any() or np.ndim(signal) != 1:
        raise ValueError("Invalid signal or timeline")
    ids = np.flatnonzero(pred == 1)
    result = np.zeros((len(ids), len(EXTRA)))
    valid = np.zeros(len(ids), bool)
    if len(p) < 50 or not len(ids) or not np.isfinite(signal).all():
        return result, valid
    z = sosfiltfilt(butter(3, [1, 40], fs=fs, btype="bandpass", output="sos"), signal)
    samples = np.rint((p[:, None] / 360 + np.arange(-48, 96) / 250) * fs).astype(int)
    safe = (samples[:, 0] >= 0) & (samples[:, -1] < len(z))
    w = z[samples.clip(0, len(z) - 1)]
    center = 42 + abs(w[:, 42:55] - np.median(w[:, 23:73], axis=1)[:, None]).argmax(1)
    w = w[np.arange(len(p))[:, None], center[:, None] + np.arange(-36, 82)]
    amp = np.ptp(w[:, 16:57], axis=1)
    core = unit(w[:, 16:57])
    slope = unit(np.diff(core, axis=1))
    tail = unit(w[:, 56:])
    long = unit(w)
    rr = np.r_[0, np.diff(p) / 360]
    after = np.r_[rr[1:], 0]
    safe &= (amp > 1e-5) & (rr > 0.22) & (rr < 2) & (after > 0.22) & (after < 2)
    typical = median_filter(rr, size=41, mode="nearest").clip(0.35, 1.6)
    early = rr / typical
    late = after / typical
    logamp = np.log(amp.clip(1e-5))
    banks = [np.flatnonzero(safe & (pred == c)) for c in (2, 0, 1)]
    for j, i in enumerate(ids):
        if not safe[i] or len(banks[1]) < 20:
            continue
        valid[j] = True
        timing = np.hypot((early - early[i]) / 0.14, (late - late[i]) / 0.23)
        rhythm = np.exp(-timing)
        similarity = (
            0.40 * (core @ core[i])
            + 0.18 * (slope @ slope[i])
            + 0.27 * (long @ long[i])
            + 0.15 * (tail @ tail[i])
        )
        size = np.exp(-abs(logamp - logamp[i]) / 0.36)
        for b, bank in enumerate(banks):
            ix = bank[bank != i]
            if not len(ix):
                continue
            # Relax timing agreement in sparse banks. Retain amplitude and shape information.
            weight = 0.06 + 0.12 * min(1.0, np.count_nonzero(timing[ix] < 1) / 8)
            affinity = (0.84 - weight) * similarity[ix] + 0.16 * size[ix] + weight * rhythm[ix]
            top = np.argsort(-affinity, kind="stable")[:9]
            top = top[affinity[top] >= affinity[top[0]] - 0.10]
            neighbors = ix[top]
            a = affinity[top]
            weights = np.exp((a - a[0]) / 0.04)
            weights /= weights.sum()

            def fit(view):
                return unit(weights @ view[neighbors]) @ view[i]

            offset = b * len(METRICS)
            result[j, offset : offset + len(METRICS)] = [
                fit(core),
                fit(slope),
                fit(tail),
                weights @ a,
                len(top),
                weights @ rhythm[neighbors],
                np.std(similarity[neighbors]),
            ]
    return result, valid
