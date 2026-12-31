"""Single-lead QRS comparisons on the multiscale grid, independent of annotations."""

import numpy as np
from scipy.signal import butter, sosfiltfilt
from src.arr import unit
from src.rsn import normalize
from src.regime import policy as prior

FIELDS = "height steep jitter corr band1 band2 call mv pv ms pre post".split()
MEASURES = "amplitude local_amp ratio_z normal_fit local_fit derivative width match support v_match v_support energy".split()


def comparisons(clean, fs, q, anchors, peers, seeds, index):
    """Use regular anchors for the normal template, excluding queries from anchor sets."""
    out = np.zeros((len(index), len(MEASURES)))
    if len(index) == 0 or anchors.sum() < 25:
        return out
    z = sosfiltfilt(butter(3, [2, 35], fs=fs, btype="bandpass", output="sos"), clean)
    sample = np.rint(q * fs / 360).astype(int)
    offsets = np.arange(-round(0.12 * fs), round(0.16 * fs) + 1)
    windows = z[(sample[:, None] + offsets).clip(0, len(z) - 1)]
    core = windows[:, abs(offsets) <= 0.08 * fs]
    amplitude = np.ptp(core, axis=1)
    energy = np.linalg.norm(windows, axis=1)
    w = unit(windows)
    slope = unit(np.diff(windows, axis=1))
    width = np.sum(abs(core) >= 0.5 * np.max(abs(core), axis=1, keepdims=True), axis=1)
    ids = np.flatnonzero(anchors)
    center = unit(np.median(w[ids], axis=0))
    direction = unit(np.median(slope[ids], axis=0))
    median = np.median(amplitude[ids])
    if median < 1e-8:
        return out
    scale = max(0.05 * median, np.median(abs(amplitude[ids] - median)))
    regular_width = max(1, np.median(width[ids]))
    regular_energy = max(1e-8, np.median(energy[ids]))
    for row, j in enumerate(index):
        i = np.searchsorted(ids, j)
        near = ids[max(0, i - 24) : i + 24]
        local = unit(np.median(w[near], axis=0))
        same = (amplitude > 0.70 * amplitude[j]) & (amplitude < 1.40 * amplitude[j])
        same[j] = False

        def compare(mask):
            other = np.flatnonzero(mask & same)
            if not len(other):
                return 0.0, 0
            fit = w[other] @ w[j]
            return np.max(fit), int((fit > 0.93).sum())

        out[row] = [
            amplitude[j] / median,
            amplitude[j] / max(1e-8, np.median(amplitude[near])),
            (amplitude[j] - median) / scale,
            w[j] @ center,
            w[j] @ local,
            slope[j] @ direction,
            width[j] / regular_width,
            *compare(peers),
            *compare(seeds),
            energy[j] / regular_energy,
        ]
    return out


def extract(signal, fs, b, peaks):
    q = b["q"]
    n = len(peaks)
    result = {k: np.zeros(n) for k in FIELDS + MEASURES}
    result.update(safe=np.zeros(n, bool), anchors=np.zeros(n, int))
    if not len(q) or not n:
        return result
    if (np.diff(q) <= 0).any() or (np.diff(peaks) <= 0).any():
        raise ValueError("Invalid timeline")
    keep = np.isin(peaks, q)
    ix = np.searchsorted(q, peaks[keep])
    if not len(ix):
        return result
    clean, veto = normalize(signal, fs)
    pos = np.rint(q * fs / 360).astype(int)
    safe = (
        b["safe"]
        & ~veto[pos.clip(0, len(veto) - 1)]
        & (pos >= 0.12 * fs)
        & (pos < len(veto) - 0.16 * fs)
    )
    quality = safe & (b["band1"] > 3) & (b["jitter"] < 0.07)
    anchors = quality & (b["band1"] > 5) & (b["ratio"] > 0.40) & (b["ratio"] < 0.60) & (b["call"] == 0)
    anchors[ix] = False
    early = quality & (b["ratio"] < 0.42) & (b["pre"] > 0.28) & (b["post"] > 0.48)
    peers = early & ((b["height"] > 1.35) | (b["corr"] < 0.80))
    seeds = early & (b["call"] == 2)
    values = comparisons(clean, fs, q, anchors, peers, seeds, ix)
    for k, v in zip(MEASURES, values.T, strict=True):
        result[k][keep] = v
    for k in FIELDS:
        result[k][keep] = b[k][ix]
    result["safe"][keep] = safe[ix]
    result["anchors"][keep] = int(anchors.sum())
    return result


def baseline(a, previous):
    grids, d = prior(a, previous)
    p, pred = grids["adaptive"]
    ix = np.flatnonzero(pred == 1)
    active = pred[a["query"]] == 1
    if not np.array_equal(ix, a["query"][active]):
        raise ValueError("Inconsistent S calls")
    keys = "l r rr recent future scatter coverage pcorr valid".split()
    return (p, pred), {k: a[k][active] for k in keys}
