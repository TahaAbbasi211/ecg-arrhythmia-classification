"""Research evidence for recovery outside the dominant normal QRS template."""

import numpy as np
from scipy.signal import butter, sosfiltfilt
from src.arr import reconstruct, unit, templates, features as previous
from src.arr_consistency import stable
from src.rsn import normalize, verify, isolated


FIELDS = (
    "pre",
    "post",
    "sum",
    "clock",
    "scatter",
    "previous",
    "following",
    "normal_shape",
    "normal_slope",
    "amplitude_ratio",
    "local_shape",
    "anchors",
    "call_n",
    "call_s",
    "call_v",
    "contrast",
    "concentration",
    "amplitude",
    "votes",
    "width",
    "relative_width",
    "slope",
    "relative_slope",
    "polarity",
    "relative_polarity",
    "late_energy",
    "early_energy",
    "ventricular_shape",
    "ventricular_support",
    "nearby",
    "stable_previous",
    "stable_following",
    "normal_distance",
)


def bank(shape, seeds):
    """Count reproducible ventricular shapes without giving the query its own vote."""
    index = np.flatnonzero(seeds)
    nearest = np.zeros(len(shape))
    count = np.zeros(len(shape))
    if len(index) < 2:
        return nearest, count
    # Bound memory and cover the full recording even during dense ectopy.
    index = index[np.linspace(0, len(index) - 1, min(len(index), 256), dtype=int)]
    for start in range(0, len(shape), 512):
        ii = np.arange(start, min(start + 512, len(shape)))
        similarity = shape[ii] @ shape[index].T
        similarity[ii[:, None] == index] = -1
        nearest[ii] = similarity.max(axis=1)
        count[ii] = (similarity > 0.95).sum(1)
    return nearest, count


def evidence(clean, fs, q, calls, a):
    """Compute on the full redetection grid, before normal-shape rejection."""
    if len(q) < 32:
        return np.empty(0, int), np.empty((0, len(FIELDS)))
    if len(q) != len(calls) or q[0] < 0 or q[-1] >= len(clean) * 360 / fs:
        raise ValueError("Invalid detection grid")
    pre, post, rr, noise = reconstruct(q)
    safe = a["safe"]
    regular = (
        safe & (calls == 0) & (np.abs(pre - 1) < 0.12) & (np.abs(post - 1) < 0.16) & (a["votes"] >= 5)
    )
    normal = templates(clean, fs, q, regular)
    z = sosfiltfilt(butter(3, [3, 38], fs=fs, btype="bandpass", output="sos"), clean)
    offsets = np.arange(-round(0.15 * fs), round(0.15 * fs) + 1)
    samples = np.rint(q * fs / 360).astype(int)
    w = z[(samples[:, None] + offsets).clip(0, len(z) - 1)]
    shape = unit(w)
    power = shape**2
    width = np.sqrt(np.sum(power * (offsets / fs) ** 2, axis=1)) * 1000
    slope = np.max(np.abs(np.diff(shape)), axis=1) * fs
    polarity = shape.max(axis=1) + shape.min(axis=1)

    def typical(v):
        return (
            float(np.median(v[regular]))
            if regular.sum() >= 20
            else float(np.median(v[safe]))
            if safe.any()
            else 0.0
        )

    relative_width = width / max(typical(width), 1e-6)
    relative_slope = slope / max(typical(slope), 1e-6)
    alternate = safe & (calls == 2) & (normal[:, 0] < 0.8) & (a["contrast"] > 1.3)
    v, vc = bank(shape, alternate)
    nearby = np.zeros(len(q))
    for lag in range(1, 13):
        similar = ((shape[lag:] * shape[:-lag]).sum(1) > 0.90) & safe[lag:] & safe[:-lag]
        nearby[lag:] += similar
        nearby[:-lag] += similar
    prev = np.r_[1, pre[:-1]]
    following = np.r_[post[1:], 1]
    x = np.column_stack(
        (
            pre,
            post,
            pre + post,
            rr / 360,
            noise,
            prev,
            following,
            normal,
            calls == 0,
            calls == 1,
            calls == 2,
            a["contrast"],
            a["concentration"],
            a["amplitude"],
            a["votes"],
            width,
            relative_width,
            slope,
            relative_slope,
            polarity,
            polarity - typical(polarity),
            power[:, offsets > 0.06 * fs].sum(1),
            power[:, offsets < -0.06 * fs].sum(1),
            v,
            vc,
            nearby,
            np.abs(prev - 1),
            np.abs(following - 1),
            1 - normal[:, 0],
        )
    )
    ok = (
        safe
        & (a["amplitude"] > 0.04)
        & (a["contrast"] > 1)
        & (np.r_[0, np.diff(q)] >= 80)
        & (np.r_[np.diff(q), 0] >= 80)
    )
    if x.shape[1] != len(FIELDS) or not np.isfinite(x).all():
        raise ValueError("Invalid waveform evidence")
    return np.flatnonzero(ok), x[ok]


def surrogate(signal, fs, a):
    clean, veto = normalize(signal, fs)
    q = a["p"]
    idx, x = evidence(clean, fs, q, a["pred"], verify(clean, veto, fs, q))
    return q[idx], x


def prepare(signal, fs, a, cfg):
    p, labels, idx, old = previous(signal, fs, a)
    baseline = stable(labels, idx, old, cfg)[0]["stable"]
    if "q" not in a:
        return dict(
            p=p,
            base=baseline,
            q=np.empty(0, int),
            x=np.empty((0, len(FIELDS))),
            existing=np.empty(0, bool),
        )
    q = a["q"]
    ii, x = evidence(normalize(signal, fs)[0], fs, q, a["calls"], a)
    q = q[ii]
    # New events cannot compete with any baseline reference at either tolerance.
    # An existing X can change only if the previous rescue pass introduced it.
    existing = np.isin(q, p[baseline == 4]) & isolated(q, a["p"])
    ok = existing | isolated(q, p)
    return dict(p=p, base=baseline, q=q[ok], existing=existing[ok], x=x[ok])
