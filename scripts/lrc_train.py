"""Fit a patient-balanced temporal contrast projection on earlier mixed segments."""

from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scripts.lrc_labels import development, cache, path, read
from scripts.verify_assets import digest
from src.lrc import observations, COLUMNS
from src.research import REPORT, save

TARGETS = ("p02571", "p08330")


def examples():
    previous = read("arm-frozen")["threshold"]
    rows = {}
    for k in sorted(development()):
        with np.load(path(k)) as f:
            truth, peaks = f["truth"], f["peaks"]
        if not len(peaks):
            continue
        with np.load(cache(k)) as f:
            _, d = observations(dict(f), previous)
        np.testing.assert_equal(peaks, d["peaks"])
        d["truth"] = truth
        rows[k] = d
    return rows


def pairs(d):
    """For each anchor contrast the closest same and opposite label in its segment."""
    y = d["truth"]
    valid = (y[0] == y[1]) & (y[0] < 2) & (d["segment"] >= 0) & (d["size"] >= 3)
    ix = np.flatnonzero(valid)
    for i in ix:
        neighbors = ix[(d["segment"][ix] == d["segment"][i]) & (ix != i)]
        delta = abs(d["peaks"][neighbors] - d["peaks"][i])
        neighbors = neighbors[np.argsort(delta, kind="stable")]
        neighbors = neighbors[abs(d["peaks"][neighbors] - d["peaks"][i]) <= 90 * 360]
        same = neighbors[y[0, neighbors] == y[0, i]]
        other = neighbors[y[0, neighbors] != y[0, i]]
        if len(same) and len(other):
            yield (i, same[0], other[0])


def fit(rows):
    parts = []
    counts = {}
    for k, d in rows.items():
        if k in TARGETS:
            continue
        ids = np.array(list(pairs(d)), int)
        if not len(ids):
            continue
        counts[k] = len(ids)
        i, j, h = ids.T
        sign = 1 - 2 * d["truth"][0, i]
        weights = np.exp(-abs(d["peaks"][i] - d["peaks"][h]) / (45 * 360))
        parts.append((d["x"][ids], sign, weights / weights.sum()))
    if not parts:
        raise ValueError("No temporal triplets")
    triplets, sign, weights = [np.concatenate(values) for values in zip(*parts, strict=True)]
    weights /= weights.sum()
    x = triplets.reshape(-1, len(COLUMNS))
    center = np.median(x, axis=0)
    scale = np.maximum(np.quantile(x, 0.75, axis=0) - np.quantile(x, 0.25, axis=0), 0.01)
    a, b, c = np.clip((triplets - center) / scale, -3, 3).transpose(1, 0, 2)
    positive = a - b
    negative = (a - c) * sign[:, None]

    # Pull nearby same-label projections together. Enforce a higher score
    # for N than S across each local discordant pair.
    def objective(w):
        u, v = positive @ w, negative @ w
        loss = weights @ (0.1 * u * u + np.logaddexp(0, -v)) + 0.05 * (w @ w)
        grad = positive.T @ (weights * 0.2 * u) - negative.T @ (weights * expit(-v)) + 0.1 * w
        return loss, grad

    result = minimize(objective, np.zeros(len(COLUMNS)), method="BFGS", jac=True)
    if not result.success:
        raise ValueError(result.message)
    return dict(
        columns=list(COLUMNS),
        center=center,
        scale=scale,
        weight=result.x,
        loss=float(result.fun),
        triplets=counts,
    )


def sources():
    files = [
        Path("src/lrc.py"),
        Path("src/arm.py"),
        Path("scripts/lrc_train.py"),
        Path("scripts/lrc_labels.py"),
        REPORT / "arm-frozen.json",
        REPORT / "arm-results.json",
        REPORT / "arm-replication.json",
    ]
    return {p.as_posix(): digest(p) for p in files}


def limits(maxima):
    """Estimate separate safety thresholds on the 0.005 grid."""
    return {
        name: np.maximum(0.80, np.ceil(200 * np.max([r[name] for r in maxima.values()], axis=0)) / 200)
        for name in ("adaptive", "rhythm")
    }


def calibrate(rows, model):
    from src.lrc import scores

    maxima = {}
    for k, d in rows.items():
        s = scores(d, model)
        true = (d["truth"] == 1).any(axis=0)
        use = true & s["eligible"]
        if not use.any():
            continue
        masks = [use & ~s["frequent"], use & s["frequent"]]
        maxima[k] = dict(
            counts=[int(m.sum()) for m in masks],
            **{
                name: [float(s[name][m].max(initial=0)) for m in masks]
                for name in ("adaptive", "rhythm")
            },
        )
    cut = limits(maxima)
    omitted = {}
    for k in maxima:
        alt = limits({j: r for j, r in maxima.items() if j != k})
        if np.array_equal(alt["adaptive"], cut["adaptive"]):
            continue
        d = rows[k]
        s = scores(d, model)
        dropped = s["eligible"] & (s["adaptive"] > alt["adaptive"][s["frequent"].astype(int)])
        omitted[k] = dict(limits=alt["adaptive"], lost=((d["truth"] == 1) & dropped).sum(1))
    return dict(limits=cut, maxima=maxima, omitted=omitted)


if __name__ == "__main__":
    rows = examples()
    model = fit(rows)
    calibration = calibrate(rows, model)
    print(calibration["limits"], calibration["omitted"])
    save(
        REPORT / "lrc-frozen.json",
        dict(model=model, previous=read("arm-frozen")["threshold"], sources=sources(), **calibration),
    )
