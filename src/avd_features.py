"""Offline candidate expansion and ventricular verification on a single physical lead."""

import numpy as np
from scipy.ndimage import uniform_filter1d, median_filter
from scipy.signal import butter, sosfiltfilt, find_peaks
from src.arr import unit

FIELDS = (
    "pre post earlier later rr pre_rel post_rel cycle asymmetry variability left_type right_type "
    "left_amp right_amp amplitude amp_ratio amp_local width offset slope slope_ratio sharpness "
    "energy focus roughness before_noise after_noise excursion polarity left_fit right_fit "
    "v_fit v_third v_amp v_rate v_support v_count n_fit n_third n_amp advantage support "
    "v_fraction local_v local_x repeat slope_fit tail_fit normal_slope type"
).split()


def expand(z, fs, p):
    """Propose local slope energy maxima far enough away to preserve 150 ms matches."""
    e = uniform_filter1d(np.gradient(z) ** 2, max(3, round(0.056 * fs)))
    pos = np.rint(p * fs / 360).astype(int).clip(0, len(z) - 1)
    peak, _ = find_peaks(e, distance=round(0.24 * fs))
    t = np.rint(peak * 360 / fs).astype(int)
    i = np.searchsorted(p, t)
    j = i.clip(1, len(p) - 1)
    safe = (t - p[j - 1] > 108) & (p[j] - t > 108)
    scale = median_filter(e[pos], size=51, mode="nearest")
    # Keep weak complexes in low-gain segments while avoiding flat gaps.
    floor = np.maximum(0.012 * scale[j], 0.002 * np.median(e[pos]))
    return t[safe & (e[peak] > np.maximum(floor, 1e-14))]


def candidates(signal, fs, p, pred):
    if (
        p.ndim != 1
        or p.shape != pred.shape
        or not np.isfinite(p).all()
        or (np.diff(p) <= 0).any()
        or not np.isin(pred, [0, 1, 2, 3, 4, 6]).all()
        or np.ndim(signal) != 1
        or not np.isfinite(fs)
        or fs < 100
    ):
        raise ValueError("Invalid lead or beat timeline")
    empty = (np.empty(0, int), np.empty(0, int), np.empty((0, len(FIELDS)), np.float32))
    if len(p) < 50 or len(signal) < fs * 5 or not np.isfinite(signal).all():
        return empty
    if p[0] < 0 or p[-1] * fs / 360 >= len(signal) + 1:
        raise ValueError("Peak outside signal")
    z = sosfiltfilt(butter(3, [1.5, 39], fs=fs, btype="bandpass", output="sos"), signal)
    added = expand(z, fs, p)
    times = np.r_[p, added]
    classes = np.r_[pred, np.full(len(added), 5, int)]
    n = len(p)
    pos = np.arange(len(times))
    insertion = np.searchsorted(p, times)
    left = (insertion - 1).clip(0, n - 1)
    right = (insertion + (pos < n)).clip(0, n - 1)
    pre = (times - p[left]) / 360
    post = (p[right] - times) / 360
    rr = np.diff(p, prepend=p[0]) / 360
    local = median_filter(rr, size=41, mode="nearest").clip(0.3, 1.9)
    scale = local[left]
    variation = median_filter(abs(rr - local), size=41, mode="nearest")[left] / scale
    sample = np.rint((times[:, None] / 360 + np.arange(-67, 68) / 250) * fs).astype(int)
    safe = (sample[:, 0] >= 0) & (sample[:, -1] < len(z))
    w = z[sample.clip(0, len(z) - 1)]
    # Center only the evidence window, never move an existing peak.
    sq = np.diff(w, axis=1) ** 2
    acc = np.column_stack([np.zeros(len(w)), sq.cumsum(1)])
    offset = np.arange(-14, 15)
    energy = (acc[:, 75 + offset] - acc[:, 59 + offset]) * (1 - 0.12 * (offset / 14) ** 2)
    shift = offset[energy.argmax(1)]
    window = w[pos[:, None], 67 + shift[:, None] + np.arange(-52, 53)]
    core = window[:, 30:75]
    diff = np.diff(core, axis=1)
    amp = np.ptp(core, axis=1).clip(1e-7)
    slope = np.max(abs(diff), axis=1).clip(1e-9)
    amp_local = median_filter(amp[:n], size=51, mode="nearest")[left]
    cdf = (diff**2).cumsum(1)
    cdf /= cdf[:, -1:].clip(1e-14)
    width = 4 * ((cdf < 0.95).sum(1) - (cdf < 0.05).sum(1))
    noise = np.diff(window, axis=1)
    before = np.median(abs(noise[:, :22]), axis=1) / amp
    after = np.median(abs(noise[:, -22:]), axis=1) / amp
    safe &= (amp > 1e-5) & (pre > 0.16) & (post > 0.16)
    vi = np.flatnonzero(safe & (classes == 2))
    ni = np.flatnonzero(safe & (classes == 0))
    ref = ni if len(ni) >= 20 else np.flatnonzero(safe & (pos < n))
    if len(ref) < 12:
        return empty
    typical = np.median(amp[ref])
    ratio = amp / typical
    morphology = unit(window[:, 24:85])
    shape = unit(core)
    derivative = unit(diff)
    tail = unit(window[:, 74:])
    # All V are checked. Expand to early or atypical N, rejects, referrals
    # and gap maxima. Keep prior S and F decisions immutable.
    test = safe & (
        (classes == 2)
        | (
            (classes == 0)
            & ((pre < 0.94 * scale) | (post > 1.16 * scale) | (abs(ratio - 1) > 0.25) | (width >= 80))
        )
        | ((classes == 4) | (classes == 6) | (classes == 5))
    )
    ids = np.flatnonzero(test)
    if not len(ids):
        return empty

    def match(indices):
        if not len(indices):
            return np.zeros((len(ids), 9))
        # Sample across time to cap memory and avoid a single dense episode.
        indices = indices[np.linspace(0, len(indices) - 1, min(len(indices), 192), dtype=int)]
        corr = 0.72 * (morphology[ids] @ morphology[indices].T) + 0.28 * (
            derivative[ids] @ derivative[indices].T
        )
        similar = np.exp(-abs(np.log(amp[ids, None] / amp[indices])))
        coupled = abs(pre[ids, None] - pre[indices])
        valid = abs(times[ids, None] - times[indices]) > 720
        score = np.where(valid, corr + 0.10 * (similar - 1), -2.0)
        best = indices[score.argmax(1)]
        third = np.partition(score, -min(3, len(indices)), axis=1)[:, -min(3, len(indices))]
        vote = (corr > 0.91) & valid & (similar > 0.66)
        return np.column_stack(
            [
                score.max(1),
                third,
                amp[ids] / amp[best],
                abs(pre[ids] - pre[best]),
                vote.sum(1),
                (vote & (coupled < 0.085)).sum(1),
                (derivative[ids] * derivative[best]).sum(1),
                (tail[ids] * tail[best]).sum(1),
                (vote & (abs(post[ids, None] - post[indices]) < 0.10)).sum(1),
            ]
        )

    v = match(vi)
    normal = match(ni)

    def density(label):
        return uniform_filter1d((pred == label).astype(float), size=51, mode="nearest")[left]

    features = np.column_stack(
        [
            pre,
            post,
            rr[left],
            rr[(right + 1).clip(0, n - 1)],
            scale,
            pre / scale,
            post / scale,
            (pre + post) / scale,
            post - pre,
            variation,
            classes[left],
            classes[right],
            amp[left] / amp,
            amp[right] / amp,
            amp,
            ratio,
            amp / amp_local,
            width,
            abs(shift) * 4,
            slope,
            slope / np.median(slope[ref]),
            slope / amp,
            (diff**2).sum(1) / amp**2,
            (diff**2).sum(1) / (noise**2).sum(1).clip(1e-12),
            np.median(abs(np.diff(diff, axis=1)), axis=1) / amp,
            before,
            after,
            np.ptp(window, axis=1) / amp,
            (core.max(1) + core.min(1) - 2 * np.median(window[:, :12], axis=1)) / amp,
            (shape * shape[left]).sum(1),
            (shape * shape[right]).sum(1),
        ]
    )
    x = np.column_stack(
        [
            features[ids],
            v[:, :5],
            np.repeat(len(vi), len(ids)),
            normal[:, :3],
            v[:, 0] - normal[:, 0],
            normal[:, 4],
            np.repeat(len(vi) / n, len(ids)),
            density(2)[ids],
            density(4)[ids],
            v[:, 5:8],
            normal[:, 6],
            classes[ids],
        ]
    )
    if x.shape != (len(ids), len(FIELDS)) or not np.isfinite(x).all():
        raise ValueError("Invalid evidence matrix")
    return times[ids], classes[ids], x.astype(np.float32)
