"""Patient-specific normal, dominant and short-lag morphology on a fixed LQR timeline."""

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.ndimage import median_filter, uniform_filter1d
from src.lqr_features import shapes

FIELDS = (
    "pre post early late cycle variation rr width focus noise gain slope sharp "
    "left right left_ratio right_ratio left_width right_width left_fit right_fit "
    "density fraction n_fit n_third n_support n_gain n_width v_fit v_third v_support "
    "v_gain v_width dominance period before after relative_before relative_after "
    "n_neighbor v_neighbor pre_lock post_lock short_pre short_post "
    "hf rough prominence polarity"
).split()


def describe(signal, fs, grid, previous):
    p, q = grid
    if (
        p.ndim != 1
        or p.shape != q.shape
        or not np.isfinite(p).all()
        or (np.diff(p) <= 0).any()
        or not np.isin(q, [0, 1, 2, 3, 4, 6]).all()
        or np.ndim(signal) != 1
        or not np.isfinite(signal).all()
        or not np.isfinite(fs)
        or fs < 100
    ):
        raise ValueError("Invalid signal or timeline")
    if len(p) < 50 or len(signal) < 5 * fs:
        return np.empty(0, int), np.empty((0, len(FIELDS)), np.float32)
    if p[0] < 0 or p[-1] * fs / 360 >= len(signal) + 1:
        raise ValueError("Peak outside recording")
    # Keep every V added by LQR, including reclassified existing peaks.
    ids = np.flatnonzero(
        (q == 2) & np.isin(p, previous) & (p > 108) & (p / 360 < len(signal) / fs - 0.30)
    )
    ids = ids[(ids > 0) & (ids < len(p) - 1)]
    if not len(ids):
        return np.empty(0, int), np.empty((0, len(FIELDS)), np.float32)
    z = sosfiltfilt(butter(3, [2, 34], fs=fs, btype="bandpass", output="sos"), signal)
    d, amp, slope, width, focus, noise = shapes(z, fs, p)
    left, right = ids - 1, ids + 1
    times = p[ids]
    rr = np.diff(p, prepend=p[0]) / 360
    typical = median_filter(rr, size=51, mode="nearest").clip(0.30, 2.0)
    ref = typical[ids]
    pre, post = rr[ids], rr[right]
    variability = median_filter(abs(rr - typical), size=51, mode="nearest")[ids] / ref

    def local(c):
        return uniform_filter1d(c.astype(float), size=51, mode="nearest")[ids]

    def match(c):
        # Sample throughout the recording, then remove the candidate and nearby beats.
        pool = np.flatnonzero((q == c) & (focus > 0.70) & (noise < 0.05) & (amp > 1e-5))
        if not len(pool):
            return np.zeros((8, len(ids)))
        pool = pool[np.linspace(0, len(pool) - 1, min(len(pool), 384), dtype=int)]
        sim = d[ids] @ d[pool].T
        sim[abs(times[:, None] - p[pool]) <= 720] = -1
        best = pool[sim.argmax(1)]
        third = np.partition(sim, -min(3, len(pool)), axis=1)[:, -min(3, len(pool))]
        support = sim > 0.94
        recent = (abs(times[:, None] - p[pool]) < 360 * 90) & support
        return np.vstack(
            [
                sim.max(1),
                third,
                support.mean(1),
                amp[ids] / amp[best],
                width[best],
                recent.sum(1),
                (support & (abs(pre[:, None] - rr[pool]) < 0.055)).mean(1),
                (support & (abs(post[:, None] - rr[(pool + 1).clip(max=len(p) - 1)]) < 0.055)).mean(1),
            ]
        )

    normal = match(0)
    vent = match(2)
    # Estimate timing in the dominant high-slope sequence. A short secondary
    # deflection can otherwise halve the local RR estimate.
    dominant = (
        (slope > median_filter(slope, size=51, mode="nearest") * 0.68) & (focus > 0.84) & (noise < 0.025)
    )
    candidates = np.flatnonzero(dominant)
    if len(candidates) < 5:
        candidates = np.arange(len(p))
    gap = np.diff(p[candidates], prepend=p[candidates[0]]) / 360
    period = median_filter(gap, size=41, mode="nearest").clip(0.33, 2.0)
    ix = np.searchsorted(candidates, ids)
    lidx = (ix - 1).clip(0, len(candidates) - 1)
    ridx = np.searchsorted(candidates, ids, side="right").clip(0, len(candidates) - 1)
    scale = period[lidx]
    before = (times - p[candidates[lidx]]) / 360
    after = (p[candidates[ridx]] - times) / 360

    def ratio(a):
        return a[ids] / median_filter(a, size=51, mode="nearest")[ids].clip(1e-8)

    def adjacent(j):
        return (d[ids] * d[j]).sum(1)

    idx = np.rint((times[:, None] / 360 + np.arange(-45, 46) / 250) * fs).astype(int)
    raw = signal[idx]
    band = z[idx]
    hf = np.median(abs(np.diff(raw - band, axis=1)), axis=1) / amp[ids]
    rough = np.median(abs(np.diff(band, n=2, axis=1)), axis=1) / amp[ids]
    prom = np.ptp(band[:, 24:67], axis=1) / np.ptp(band, axis=1).clip(1e-9)
    polarity = (band.max(1) + band.min(1) - 2 * np.median(band[:, :12], axis=1)) / amp[ids]
    x = np.column_stack(
        [
            pre,
            post,
            pre / ref,
            post / ref,
            (pre + post) / ref,
            variability,
            ref,
            width[ids],
            focus[ids],
            noise[ids],
            ratio(amp),
            ratio(slope),
            slope[ids] / amp[ids],
            q[left],
            q[right],
            amp[left] / amp[ids],
            amp[right] / amp[ids],
            width[left],
            width[right],
            adjacent(left),
            adjacent(right),
            local(q == 2),
            np.full(len(ids), np.mean(q == 2)),
            *normal[:5],
            *vent[:5],
            dominant[ids],
            scale,
            before,
            after,
            before / scale,
            after / scale,
            normal[5],
            vent[5],
            vent[6],
            vent[7],
            local(rr < 0.34),
            local(np.roll(rr, -1) < 0.34),
            hf,
            rough,
            prom,
            polarity,
        ]
    )
    if not np.isfinite(x).all() or x.shape[1] != len(FIELDS):
        raise ValueError("Invalid patient features")
    return times, x.astype(np.float32)
