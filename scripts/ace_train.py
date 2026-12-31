"""Patient-balanced rhythm models with class-conditional patient invariance."""

from pathlib import Path
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize
from scripts.ace_data import download, history
from scripts.acp_cache import cache
from scripts.dro_report import read
from scripts.lpr_audit import reference, labels
from scripts.verify_assets import digest
from src.ace import features, observations, COLUMNS
from src.research import REPORT, save

TARGETS = ("p02571", "p08330", "p09392")


def development():
    r = read("lrc-results")["records"]
    return r["development"] | r["held"]


def examples():
    hashes = history()
    parent = read("lrc-frozen")
    rows = {}
    for k, old in sorted(development().items()):
        if not old["36"]["adaptive"]["calls"][0]:
            continue
        download((k, hashes[k]))
        with np.load(cache(k)) as f:
            (p, pred), d = observations(dict(f), parent)
        t, y = reference(k)
        d["truth"] = np.stack([labels(p, t, y, tol)[pred == 1] for tol in (36, 54)])
        rows[k] = d
    return rows


def optimize(z, y, groups):
    """Penalize between-patient spread of projected means within each class."""
    weights = np.zeros(len(y))
    shifts = []
    for value in (0, 1):
        patients = np.unique(groups[y == value])
        if not len(patients):
            raise ValueError("Both classes are required")
        means = []
        for patient in patients:
            j = (y == value) & (groups == patient)
            weights[j] = 0.5 / (len(patients) * j.sum())
            means.append(z[j].mean(0))
        shifts.append((means - np.mean(means, axis=0)) / np.sqrt(len(means)))
    delta = np.vstack(shifts)
    penalty = 0.08 * np.eye(z.shape[1]) + 0.2 * delta.T @ delta
    penalty[-1, -1] = 0

    def objective(w):
        score = z @ w
        loss = weights @ (np.logaddexp(0, score) - y * score) + 0.5 * w @ penalty @ w
        grad = z.T @ (weights * (expit(score) - y)) + penalty @ w
        return loss, grad

    result = minimize(objective, np.zeros(z.shape[1]), method="BFGS", jac=True)
    if not result.success:
        raise ValueError(result.message)
    return result.x


def fit(rows):
    data = []
    for k, d in sorted(rows.items()):
        if k in TARGETS:
            continue
        t, u = d["truth"]
        valid = (t == u) & (t <= 1) & (d["segment"] >= 0) & ~d["protected"] & d["valid"]
        if valid.any():
            data.append((k, features(d)[valid], (t[valid] == 0).astype(int)))
    x = np.concatenate([v for _, v, _ in data])
    y = np.concatenate([v for _, _, v in data])
    g = np.concatenate([np.full(len(v), j) for j, (_, v, _) in enumerate(data)])
    lo, center, hi = np.quantile(x, [0.25, 0.5, 0.75], axis=0)
    scale = np.maximum(hi - lo, 0.025)
    z = np.column_stack((np.clip((x - center) / scale, -3, 3), np.ones(len(x))))
    weights = []
    for i in range(7):
        ix = (g % 7) != i
        weights.append(optimize(z[ix], y[ix], g[ix]))
    return dict(
        columns=list(COLUMNS),
        center=center,
        scale=scale,
        coef=weights,
        patients=[k for k, _, _ in data],
        counts=np.bincount(y, minlength=2),
    )


def sources():
    paths = [
        Path("scripts/ace_train.py"),
        Path("src/ace.py"),
        Path("src/lrc.py"),
        REPORT / "lrc-results.json",
        REPORT / "lrc-frozen.json",
    ]
    return {p.as_posix(): digest(p) for p in paths}


def limits(maxima):
    # Include unknown outcomes in the exclusion set. A route without
    # calibration support must remain disabled.
    worst = np.max(np.array(list(maxima.values())), axis=0)
    return np.where(worst > 0, np.ceil(worst * 100) / 100 + 0.005, 10.0)


def calibrate(rows, model):
    from src.ace import scores

    maxima = {}
    for k, d in rows.items():
        s = scores(d, model)
        unsafe = (d["truth"] != 0).any(axis=0)
        masks = s["masks"] & unsafe
        if masks.any():
            maxima[k] = np.where(masks, s["evidence"], 0.0).max(axis=1)
    cut = limits(maxima)
    omitted = {}
    for k in maxima:
        alt = limits({j: v for j, v in maxima.items() if j != k})
        if np.array_equal(alt, cut):
            continue
        s = scores(rows[k], model)
        changes = (s["masks"] & (s["evidence"] > alt[:, None])).any(axis=0)
        omitted[k] = dict(
            limits=alt, refs=[np.bincount(y[changes], minlength=6) for y in rows[k]["truth"]]
        )
    return dict(maxima=maxima, limits=cut, omitted=omitted)


if __name__ == "__main__":
    rows = examples()
    model = fit(rows)
    cfg = calibrate(rows, model)
    print(cfg["limits"], cfg["omitted"])
    save(
        REPORT / "ace-frozen.json",
        dict(sources=sources(), model=model, previous=read("lrc-frozen"), **cfg),
    )
