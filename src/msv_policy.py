"""Selective recovery using timing stability, multiple bands and model agreement."""

import numpy as np
from scipy.ndimage import median_filter
from src.rsn import isolated


def repaired(a, floor, size):
    """Estimate RR without using weak complexes as interval boundaries."""
    keep = a["safe"] & (a["height"] > floor) & (a["band1"] > 1.8)
    ix = np.flatnonzero(keep)
    out = np.zeros((len(keep), 6))
    if len(ix) > 24:
        rr = np.diff(a["q"][ix]) / 360
        ratio = rr / median_filter(rr, size=size, mode="nearest")
        noise = median_filter(abs(ratio - 1), size=size, mode="nearest")
        out[ix[2:-2]] = np.stack(
            [ratio[1:-2], ratio[2:-1], ratio[:-3], ratio[3:], noise[1:-2], rr[1:-2]], 1
        )
    return out.T


def early(a, floor, size):
    left, right, previous, following, noise, interval = repaired(a, floor, size)
    return (
        (left > 0.38)
        & (left < 0.68)
        & (right > 1.05)
        & (right < 1.38)
        & (left + right < 1.94)
        & (abs(previous - 1) < 0.08)
        & (abs(following - 1) < 0.08)
        & (noise < 0.07)
        & (interval > 0.36)
    )


def strong(a):
    return a["safe"] & (a["band0"] > 1.5) & (a["band1"] > 2.7) & (a["band2"] > 2) & (a["jitter"] <= 0.05)


def doublets(a, high):
    """Require consecutive non-normal beats and a pause following the pair."""
    shape = high & (a["corr"] < -0.25) & (a["height"] > 0.42) & (a["steep"] < 0.97) & (a["support"] >= 3)
    gap = a["post"][:-1]
    matches = (
        shape[:-1]
        & shape[1:]
        & (gap > 0.30)
        & (gap < 0.5)
        & (a["post"][1:] > 0.65)
        & (a["support"][:-1] >= 12)
        & (abs(a["pre"][:-1] - a["center"]) < 0.08)
        & (a["call"][1:] == 2)
    )
    return np.r_[matches, False] | np.r_[False, matches]


def decide(a):
    pre, post = a["pre"], a["post"]
    high = strong(a)
    coupled = abs(pre - a["center"]) < np.clip(a["mad"] * 4, 0.08, 0.15)
    common = (
        high
        & coupled
        & (a["ratio"] < 0.375)
        & (pre > 0.30)
        & (pre < 0.62)
        & (post > 0.65)
        & (a["height"] > 0.42)
        & (a["steep"] < 0.97)
    )
    repeated = common & (
        (a["neighbors"] >= 3) | ((a["support"] >= 3) & (a["corr"] < 0.3) & (a["call"] == 2))
    )
    # Require both waveform consensus and sustained alternation across this recording.
    dense = bool(
        a["seeds"] >= 100
        and a["mad"] < 0.04
        and repeated.mean() > 0.10
        and (a["neighbors"][repeated] >= 4).mean() > 0.65
        and (a["call"][repeated] == 2).mean() > 0.60
        and (a["corr"][repeated] < 0.4).mean() > 0.50
    )
    pairs = doublets(a, high) & dense
    # Ordinary recoveries need agreement of two fixed learners. Restrict additional
    # weaker proposals to inverted, low-amplitude, recurring complexes.
    gap = abs(a["mv"] - a["pv"])
    distinct = (
        common
        & (a["corr"] < 0.4)
        & (a["call"] == 2)
        & (a["support"] >= 3)
        & (a["seeds"] >= 8)
        & (a["mad"] < 0.05)
        & (a["band1"] > 4)
        & (pre > 0.36)
        & (a["height"] < 1.5)
    )
    agreement = (a["mv"] > 0.65) & (a["pv"] > 0.5) & (a["ms"] < 0.04) & (gap < 0.28)
    inverted = (
        (a["corr"] < -0.70)
        & (a["height"] < 0.74)
        & (a["support"] >= 6)
        & (a["seeds"] >= 10)
        & (a["mv"] > 0.65)
        & (a["pv"] > 0.33)
        & (gap < 0.36)
        & (a["ms"] < 0.15)
    )
    ventricular = (distinct & (agreement | inverted)) | (dense & repeated) | pairs
    # The only override is a prior S consistently in the premature phase.
    override = dense & repeated & (a["existing"] == 1) & (a["neighbors"] >= 3)
    v = ventricular & (a["available"] | override)
    normal = (
        high
        & (a["corr"] > 0.96)
        & (a["height"] > 0.75)
        & (a["height"] < 1.3)
        & (abs(a["steep"] - 1) < 0.15)
        & (a["call"] != 2)
        & a["available"]
    )
    stable = early(a, 0.42, 21)
    votes = stable.astype(int) + early(a, 0.37, 17) + early(a, 0.47, 25)
    s = normal & stable & (votes >= 2) & ~ventricular & (not dense)
    return dict(
        s=s.astype(bool),
        v=v,
        dense=dense,
        pairs=pairs,
        override=override,
        disagreement=gap,
        votes=votes,
        raw_s=normal & stable & (not dense),
        raw_v=(distinct & a["available"]) | (dense & v),
    )


def merge(a, s, v):
    q, p, pred = a["q"], a["p"], a["pred"]
    if (
        len(p) != len(pred)
        or (np.diff(p) <= 0).any()
        or (np.diff(q) <= 0).any()
        or any(m.shape != q.shape or m.dtype != bool for m in (s, v))
        or np.any(s & v)
    ):
        raise ValueError("Invalid timeline or conflicting decisions")
    take = s | v
    old = np.isin(q, p)
    new = take & ~old
    if not isolated(q[new], p).all() or (np.diff(q[new]) <= 108).any():
        raise ValueError("Competing recovered event")
    change = old & take
    ix = np.searchsorted(p, q[change])
    if not ((pred[ix] == 4) | ((pred[ix] == 1) & v[change])).all():
        raise ValueError("Protected event")
    result = pred.copy()
    labels = np.where(s, 1, 2)
    result[ix] = labels[change]
    peaks = np.r_[p, q[new]]
    order = np.argsort(peaks)
    return peaks[order], np.r_[result, labels[new]][order]


def evaluate(a):
    old = (a["p"], a["pred"])
    if not len(a["q"]):
        return dict(previous=old, proposals=old, preserve_s=old, adaptive=old), {}
    d = decide(a)
    grids = dict(
        previous=old,
        proposals=merge(a, d["raw_s"], d["raw_v"]),
        preserve_s=merge(a, d["s"], d["v"] & ~d["override"]),
        adaptive=merge(a, d["s"], d["v"]),
    )
    return grids, d
