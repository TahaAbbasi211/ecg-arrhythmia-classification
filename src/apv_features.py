"""Patient-specific pause and amplitude-independent QRS evidence without labels."""

import numpy as np
from scipy.signal import butter, sosfiltfilt
from src.arr import unit
from src.ibv_features import nearest

EXTRA = (
    "usable lead_in pause rr cycle delay_min delay_fit delay_mad supports "
    "amplitude snr shape_v slope_v tail_v shape_n slope_n tail_n agreement "
    "similar_v similar_n flanked noise"
).split()


def extract(signal, fs, a, peaks):
    q = a["q"]
    values = np.zeros((len(peaks), len(EXTRA)))
    out = dict(zip(EXTRA, values.T, strict=True))
    if not len(peaks) or len(q) < 32:
        return out
    ix = nearest(q, peaks)
    z = sosfiltfilt(butter(3, [2, 42], fs=fs, btype="bandpass", output="sos"), signal)
    sample = np.rint((q[:, None] / 360 + np.arange(-60, 91) / 250) * fs).astype(int)
    valid = (
        a["safe"]
        & (sample[:, 0] >= 0)
        & (sample[:, -1] < len(z))
        & (a["jitter"] < 0.07)
        & (a["band1"] > 2.5)
    )
    w = z[sample.clip(0, len(z) - 1)]
    center = 54 + abs(w[:, 54:67] - np.median(w[:, 30:90], axis=1)[:, None]).argmax(1)
    w = w[np.arange(len(q))[:, None], center[:, None] + np.arange(-48, 84)]
    core = w[:, 30 : 51 + 16]
    amp = np.ptp(core, axis=1)
    valid &= amp > 1e-6
    short = unit(core)
    slope = unit(np.diff(core, axis=1))
    tail = unit(w[:, 24:124])
    noise = np.median(abs(np.diff(w[:, :26], axis=1)), axis=1)
    snr = amp / np.maximum(noise, 1e-6)
    # Bypass secondary deflections within 360 ms when estimating coupling.
    left = np.searchsorted(q, q - 130, side="right").clip(1, len(q)) - 1
    right = np.searchsorted(q, q + 130).clip(0, len(q) - 1)
    pre = (q - q[left]) / 360
    post = (q[right] - q) / 360
    clean = valid & (snr > 12)
    norm = np.flatnonzero(clean & (a["call"] == 0) & (pre > 0.4) & (pre < 1.6))
    v = np.flatnonzero(
        clean & (a["call"] == 2) & (pre >= 0.36) & (pre < 1.1) & (post > 0.40) & (post < 1.8)
    )
    if len(norm) < 24 or len(v) < 4:
        return out
    for j, i in enumerate(ix):
        if not valid[i] or abs(q[i] - peaks[j]) > 7 or left[i] >= i or right[i] <= i:
            continue
        pos = np.searchsorted(norm, i)
        near = norm[max(pos - 48, 0) : pos + 48]
        near = near[near != i]
        rr = np.median(pre[near])
        reference = v[(v != i) & (abs(pre[v] - pre[i]) < 0.20 * rr)]
        if len(reference) < 4:
            continue
        # Select V neighbors by normalized morphology and coupling, never by the query pause.
        fit = (
            0.45 * (short[reference] @ short[i])
            + 0.35 * (tail[reference] @ tail[i])
            + 0.20 * (slope[reference] @ slope[i])
        )
        weight = fit - 0.3 * abs(pre[reference] - pre[i]) / rr
        ids = reference[np.argsort(-weight, kind="stable")[:24]]
        median = np.median(post[ids])
        mad = np.median(abs(post[ids] - median))
        floor = np.clip(median - 1.5 * max(mad, 0.03 * rr), 0.95 * rr, 1.35 * rr)

        def compare(group):
            return [x[i] @ unit(np.median(x[group], axis=0)) for x in (short, slope, tail)]

        match = compare(ids)
        normal = compare(near)
        neighbors = clean & (abs(pre - pre[i]) < 0.10 * rr) & (abs(post - post[i]) < 0.18 * rr)
        neighbors[i] = False
        vv = (a["call"] == 2) & neighbors
        nn = (a["call"] == 0) & neighbors
        surrounding = (a["call"][[left[i], right[i]]] == 0) & valid[[left[i], right[i]]]
        values[j] = [
            1,
            pre[i],
            post[i],
            rr,
            (pre[i] + post[i]) / rr,
            floor,
            median,
            mad,
            len(ids),
            amp[i] / np.median(amp[near]),
            snr[i],
            *match,
            *normal,
            (vv.sum() + 1) / (neighbors.sum() + 2),
            (tail[vv] @ tail[i] > 0.95).sum(),
            (tail[nn] @ tail[i] > 0.95).sum(),
            surrounding.sum(),
            noise[i] / max(1e-6, np.median(noise[near])),
        ]
    return out
