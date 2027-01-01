"""Offline pre-QRS verification and patient-specific templates on the PNM grid."""

import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.ndimage import median_filter, uniform_filter1d
from src.arr import unit
from src.lqr_features import shapes

LOCAL = (
    "kind pre post early late cycle variation width focus noise gain slope left right "
    "left_amp right_amp left_fit right_fit n_fit n_third n_support n_gain n_width v_fit "
    "v_support near_n surrounding_n old_v restored density rr before after clean_pre clean_post "
    "clean_cycle p_fit p_median p_gain p_time p_noise p_visible p_strength p_ratio"
).split()


def atrial(signal, fs, p):
    # This window is a P-wave proxy. Remove endpoint trend to reduce T-tail bias.
    band = sosfiltfilt(butter(3, [2, 16], btype="bandpass", fs=fs, output="sos"), signal)
    idx = np.rint((p[:, None] / 360 + np.arange(-65, -18) / 250) * fs).astype(int)
    w = band[idx.clip(0, len(signal) - 1)]
    w -= np.linspace(w[:, :5].mean(1), w[:, -5:].mean(1), w.shape[1]).T
    amp = np.ptp(w, axis=1).clip(1e-8)
    peak = abs(w).argmax(1)
    noise = np.median(abs(np.diff(w, axis=1)), axis=1) / amp
    return unit(w).astype(np.float32), amp, (65 - peak) * 4, noise


def extract(signal, fs, grid, checked, original):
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
        or original.shape != p.shape
    ):
        raise ValueError("Invalid signal or PNM grid")
    empty = (
        np.empty(0, int),
        np.empty((0, len(LOCAL)), np.float32),
        np.empty((0, 67), np.float32),
        np.empty(0, int),
    )
    if len(p) < 50 or len(signal) < 5 * fs:
        return empty
    if p[0] < 0 or p[-1] * fs / 360 >= len(signal) + 1:
        raise ValueError("Peak outside recording")
    z = sosfiltfilt(butter(3, [2, 34], fs=fs, btype="bandpass", output="sos"), signal)
    d, amp, slope, width, focus, noise = shapes(z, fs, p)
    wave, pa, pt, pn = atrial(signal, fs, p)
    rr = np.diff(p, prepend=p[0]) / 360
    typical = median_filter(rr, size=51, mode="nearest").clip(0.30, 2.0)
    valid = (p > 110) & (p / 360 < len(signal) / fs - 0.31) & (amp > 1e-5)
    normal = np.flatnonzero(valid & (q == 0) & (focus > 0.83) & (noise < 0.03) & (rr > 0.34))
    if len(normal) < 12:
        return empty
    # Retain clean examples used only for donor learning. Never change those N.
    anchors = normal[np.linspace(0, len(normal) - 1, min(len(normal), 96), dtype=int)]
    typical_amp = np.median(amp[normal])
    typical_slope = np.median(slope[normal])
    gain = amp / typical_amp
    strength = slope / max(typical_slope, 1e-8)
    allowed = (q == 4) & (focus > 0.55) & (strength > 0.25) & (gain > 0.2)
    allowed |= (q == 2) & np.isin(p, checked)
    ids = np.flatnonzero(valid & allowed)
    ids = ids[(ids > 0) & (ids < len(q) - 1)]
    if not len(ids):
        return empty
    left, right = ids - 1, ids + 1
    pre, post = rr[ids], rr[right]
    ref = typical[ids]
    variation = median_filter(abs(rr - typical), size=51, mode="nearest")[ids] / ref
    strong = ((q <= 3) | ((strength > 0.65) & (focus > 0.88) & (noise < 0.02))) & valid
    clean = np.flatnonzero(strong)
    timing = np.diff(p[clean], prepend=p[clean][0]) / 360
    li = (np.searchsorted(clean, ids) - 1).clip(0, len(clean) - 1)
    ri = np.searchsorted(clean, ids, side="right").clip(0, len(clean) - 1)
    period = median_filter(timing, size=41, mode="nearest")[li].clip(0.32, 2)
    before = (p[ids] - p[clean[li]]) / 360
    after = (p[clean[ri]] - p[ids]) / 360

    def match(pool):
        sample = pool[np.linspace(0, len(pool) - 1, min(len(pool), 320), dtype=int)]
        dist = abs(p[ids, None] - p[sample])
        sim = d[ids] @ d[sample].T
        sim[dist <= 720] = -1
        return sim, dist, sample

    sim, dist, sample = match(normal)
    best = sample[sim.argmax(1)]
    n_fit = sim.max(1)
    n_third = np.partition(sim, -3)[:, -3]
    n_support = (sim > 0.94).mean(1)
    near = ((dist < 360 * 90) & (sim > 0.95)).sum(1)
    vent = np.flatnonzero(valid & (q == 2))
    if len(vent):
        vs = match(vent)[0]
        v_fit, v_support = vs.max(1), (vs > 0.94).mean(1)
    else:
        v_fit = v_support = np.zeros(len(ids))
    # Compare pre-QRS shapes only to normal anchors with spacing for a P wave.
    control = (rr[sample] > 0.46) & (pa[sample] < 0.5 * amp[sample])
    ps = wave[ids] @ wave[sample].T
    ps[(dist <= 720) | ~control[None, :]] = -1
    median = unit(np.median(wave[sample[control]], axis=0)) if control.any() else np.zeros(wave.shape[1])
    visible = (
        (pre > 0.36)
        & (pa[ids] > 0.012 * amp[ids])
        & (pa[ids] < 0.50 * amp[ids])
        & (pt[ids] >= 96)
        & (pt[ids] <= 232)
        & (pn[ids] < 0.1)
    )

    def density(label):
        return uniform_filter1d((q == label).astype(float), 51, mode="nearest")[ids]

    def corr(j):
        return (d[ids] * d[j]).sum(1)

    x = np.column_stack(
        [
            q[ids],
            pre,
            post,
            pre / ref,
            post / ref,
            (pre + post) / ref,
            variation,
            width[ids],
            focus[ids],
            noise[ids],
            gain[ids],
            strength[ids],
            q[left],
            q[right],
            amp[left] / amp[ids],
            amp[right] / amp[ids],
            corr(left),
            corr(right),
            n_fit,
            n_third,
            n_support,
            amp[ids] / amp[best],
            width[best],
            v_fit,
            v_support,
            near,
            density(0),
            original[ids] == 2,
            np.full(len(ids), np.mean((original == 2) & (q == 0))),
            density(4),
            period,
            before,
            after,
            before / period,
            after / period,
            (before + after) / period,
            ps.max(1),
            wave[ids] @ median,
            pa[ids] / np.median(pa[normal]),
            pt[ids],
            pn[ids],
            visible,
            pa[ids] / amp[ids],
            pa[ids] / pa[best],
        ]
    )
    if x.shape[1] != len(LOCAL) or not np.isfinite(x).all():
        raise ValueError("Invalid verification matrix")
    return p[ids], x.astype(np.float32), np.vstack([d[ids], d[anchors]]), p[anchors]
