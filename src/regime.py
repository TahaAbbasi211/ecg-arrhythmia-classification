"""Offline episode detection and morphology-guided reclassification of residual S calls."""

import numpy as np
from scipy.special import expit
from src.hvr import policy as previous_policy

CORE = "rr l r recent future coupling ratio nearby repeat scatter mad repeats noise short long return_ratio".split()
SHAPE = "corr pcorr similarity compact scale minimum maximum gain stability agreement amp ms mv pv high members support before after".split()
RELATIVE = "recent future pcorr similarity scale corr minimum coupling".split()
LOCAL = "period spread early density relative frequency episode_scatter episode_pcorr".split()
FIELDS = (
    "episode regime spread density corr pcorr similarity recent future score shift threshold".split()
)


def regimes(p):
    """Merge neighboring 24-beat blocks with similar dispersion and median RR."""
    if p.ndim != 1 or not np.isfinite(p).all() or (np.diff(p) <= 0).any():
        raise ValueError("Invalid peak timeline")
    ids = np.zeros(len(p), int)
    kind = np.zeros(len(p), int)
    if len(p) < 2:
        return ids, kind
    start = episode = 0
    last = None
    period = 1.0
    for i in range(0, len(p), 24):
        j = min(i + 24, len(p))
        rr = np.diff(p[max(0, i - 1) : j])
        if len(rr) < 10:
            rr = np.diff(p[max(0, j - 24) : j])
        median = np.median(rr)
        spread = np.median(abs(rr / median - 1))
        state = 2 if spread >= 0.11 else 1 if spread >= 0.05 or (rr < 0.8 * median).sum() >= 3 else 0
        if last is None or state != last or i - start >= 120 or abs(median / period - 1) > 0.12:
            start = i
            episode += 1
            period = median
            last = state
        ids[i:j] = episode
        kind[i:j] = state
    return ids, kind


def context(p, ix, d):
    ids, kind = regimes(p)
    episode = ids[ix]
    n = len(ix)
    shift = np.zeros(n)
    cols = {}
    for name in RELATIVE:
        a = d[name]
        center = np.median(a) if n else 0.0
        cols["median_" + name] = np.full(n, center)
        cols["delta_" + name] = a - center
    period = np.diff(p, prepend=p[:1]) / 360
    x = np.zeros((n, len(LOCAL)))
    for key in np.unique(episode):
        j = episode == key
        rr = period[ids == key]
        rr = rr[(rr > 0.24) & (rr < 2.2)]
        if not len(rr):
            continue
        m = np.median(rr)
        mad = np.median(abs(rr / m - 1))
        early = (rr < 0.8 * m).mean()
        x[j, 0] = m
        x[j, 1] = mad
        x[j, 2] = early
        x[j, 3] = j.sum() / len(rr)
        x[j, 4] = d["rr"][j] / m
        x[j, 5] = np.mean(abs(d["rr"][j, None] - rr) < 0.035, axis=1)
        x[j, 6] = np.median(d["scatter"][j])
        x[j, 7] = np.median(d["pcorr"][j])
        shift[j] = np.clip(
            0.18 * (mad - 0.06) + 0.12 * (early - 0.10) - 0.12 * j.sum() / len(rr), -0.035, 0.035
        )
    cols.update(zip(LOCAL, x.T, strict=True))
    cols["n"] = np.full(n, n)
    cols["rate"] = np.full(n, n / max(len(p), 1))
    cols["regime"] = kind[ix]
    cols["patient_scatter"] = np.full(n, np.median(d["scatter"]) if n else 0.0)
    return cols, episode, shift


def features(p, ix, d):
    cols, episode, shift = context(p, ix, d)
    x = np.column_stack([d[n] for n in CORE + SHAPE] + list(cols.values()))
    valid = (
        (len(p) >= 50)
        & d["valid"]
        & ~d["protected"]
        & (d["corr"] > 0.94)
        & (d["recent"] > 0.3)
        & (d["recent"] < 1.1)
        & (d["future"] > 0.25)
        & (d["coverage"] >= 12)
        & (d["ms"] < 0.5)
        & np.isfinite(x).all(axis=1)
    )
    eligible = (
        valid
        & (d["corr"] > 0.965)
        & (d["rr"] > 0.45)
        & (d["scale"] > 0.4)
        & (d["scale"] < 2.5)
        & (d["recent"] < 0.9)
        & (d["future"] < 0.95)
        & (d["mv"] < 0.5)
        & (d["pv"] < 0.5)
    )
    # A sparse S history gives little context. Require stable local morphology or repeated coupling.
    sparse = len(ix) <= 12
    if sparse:
        eligible &= (d["stability"] > 0.8) | (d["nearby"] >= 3)
    route = cols["regime"] + 3 * int(sparse)
    return dict(
        d,
        **cols,
        x=x,
        columns=CORE + SHAPE + list(cols),
        episode=episode,
        shift=shift,
        valid=valid,
        eligible=eligible,
        route=route,
    )


def observations(a, previous):
    grids, old = previous_policy(a, previous)
    p, pred = grids["adaptive"]
    ix = np.flatnonzero(pred == 1)
    mask = pred[a["query"]] == 1
    if not np.array_equal(ix, a["query"][mask]):
        raise ValueError("Inconsistent candidates")
    d = {k: a[k][mask] for k in CORE + SHAPE + ["valid", "coverage"]}
    d["protected"] = old["protected"][pred[grids["previous"][1] == 1] == 1]
    return (p, pred), features(p, ix, d)


def margin(x, model):
    if x.ndim != 2 or x.shape[1] != len(model["columns"]) or not np.isfinite(x).all():
        raise ValueError("Invalid recovered beat evidence")
    score = np.full(len(x), float(model["bias"]))
    for tree in model["trees"]:
        f, lower, upper, threshold, value = map(np.asarray, tree)
        idx = np.zeros(len(x), int)
        for _ in range(len(f)):
            branch = f[idx] >= 0
            if not branch.any():
                break
            nodes = idx[branch]
            left = x[branch, f[nodes]] <= threshold[nodes]
            idx[branch] = np.where(left, lower[nodes], upper[nodes])
        else:
            raise ValueError("Cyclic tree")
        score += value[idx]
    return score


def evidence(d, model):
    if model["columns"] != d["columns"]:
        raise ValueError("Feature schema changed")
    score = np.zeros(len(d["route"]))
    eligible = d["eligible"]
    if eligible.any():
        score[eligible] = expit(margin(d["x"][eligible], model))
    return score


def decide(previous, d, frozen):
    p, base = previous
    ix = np.flatnonzero(base == 1)
    limits = np.asarray(frozen["limits"])
    if limits.shape != (6,) or not np.isfinite(limits).all() or np.any(limits < 0.40):
        raise ValueError("Invalid episode limits")
    score = evidence(d, frozen["model"])
    threshold = limits[d["route"]] - d["shift"]

    def apply(cut):
        out = base.copy()
        out[ix[d["eligible"] & (score > cut)]] = 0
        return p, out

    return dict(
        previous=previous,
        static=apply(limits[d["route"]]),
        adaptive=apply(threshold),
        conservative=apply(threshold + 0.05),
    ), dict(d, score=score, threshold=threshold)


def policy(a, frozen):
    return decide(*observations(a, frozen["previous"]), frozen)
