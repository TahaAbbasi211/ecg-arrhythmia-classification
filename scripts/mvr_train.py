"""Patient-balanced one-vs-rest training and disjoint class-specific calibration."""

import numpy as np
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from scripts.arr_cache import split
from scripts.mvr_cache import cache
from src.mvr import FIELDS
from src.mvr_scores import margin
from src.research import REPORT, save


def dataset(role):
    rng = np.random.default_rng(42)
    rows = []
    for k in split()[role]:
        with np.load(cache(k)) as a:
            if a["role"].item() != role:
                raise ValueError("Changed role")
            y = a["y"]
            idx = np.flatnonzero(y != 4)
            if role == "train":
                # Keep every rare beat, subsample abundant N and unmatched negatives.
                parts = []
                for c in (0, 1, 2, 5):
                    ids = np.flatnonzero(y == c)
                    parts.append(
                        rng.choice(ids, 1000, replace=False) if c in (0, 5) and len(ids) > 1000 else ids
                    )
                idx = np.concatenate(parts)
            rows.append((a["x"][idx], y[idx], np.repeat(k, len(idx))))
    return tuple(np.concatenate(parts) for parts in zip(*rows, strict=True))


def balance(y, patient):
    """Equal mass per patient within a class, taper very small groups below ten."""
    weights = np.zeros(len(y))
    for c in np.unique(y):
        take = y == c
        _, ix, counts = np.unique(patient[take], return_inverse=True, return_counts=True)
        w = 1 / np.maximum(counts[ix], 10)
        weights[take] = w / w.mean()
    return weights


def metrics(truth, p):
    error = truth - p
    bins = np.minimum((p * 10).astype(int), 9)
    return dict(
        brier=float(np.mean(error**2)),
        ece=float(np.abs(np.bincount(bins, weights=error)).sum() / len(p)),
    )


def train(fit, cal, label):
    x, y, u = fit
    z, h, v = cal
    if set(u) & set(v):
        raise ValueError("Shared patient in calibration")
    weights = balance(y, u)
    model = HistGradientBoostingClassifier(
        max_iter=75,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=2,
        learning_rate=0.10,
        random_state=42,
        early_stopping=False,
    )
    model.fit(x, (y == label).astype(int), sample_weight=weights)
    trees = []
    for layer in model._predictors:
        nd = layer[0].nodes
        trees.append(
            [
                np.where(nd["is_leaf"], -1, nd["feature_idx"].astype(int)),
                nd["left"],
                nd["right"],
                nd["num_threshold"],
                nd["value"],
            ]
        )
    cfg = dict(bias=float(model._baseline_prediction.item()), trees=trees)
    logits = model.decision_function(z)
    np.testing.assert_allclose(margin(z[::17], cfg), logits[::17], atol=1e-8)
    truth = (h == label).astype(int)
    _, ix, count = np.unique(v, return_inverse=True, return_counts=True)
    wt = 1 / np.maximum(count[ix], 100)
    reg = LogisticRegression(max_iter=500).fit(logits[:, None], truth, sample_weight=wt / wt.mean())
    slope = float(reg.coef_.item())
    offset = float(reg.intercept_.item())
    if not slope > 0:
        raise ValueError("Calibration is not monotone")
    positive = weights[y == label]
    mass = np.bincount(np.unique(u[y == label], return_inverse=True)[1], weights=positive)
    stats = dict(
        fit=len(y),
        positive=len(positive),
        donors=len(mass),
        max_share=float(mass.max() / mass.sum()),
        unweighted_share=float(np.unique(u[y == label], return_counts=True)[1].max() / len(positive)),
        calibration=len(h),
        references=int(truth.sum()),
        calibration_donors=len(set(v[truth == 1])),
        raw=metrics(truth, expit(logits)),
        scaled=metrics(truth, expit(logits * slope + offset)),
    )
    print(label, stats, flush=True)
    return dict(**cfg, slope=slope, offset=offset, stats=stats)


if __name__ == "__main__":
    fit, cal = dataset("train"), dataset("calibration")
    cfg = dict(fields=FIELDS, roles=split(), V=train(fit, cal, 2), S=train(fit, cal, 1))
    save(REPORT / "mvr-frozen.json", cfg)
