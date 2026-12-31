"""Cross-patient discriminants with one vote per patient and reference class."""

import numpy as np
from scipy.special import expit
from src.cpt_features import NAMES, DIRECT


def fit(x, y, patients):
    from sklearn.linear_model import LogisticRegression

    people, groups = np.unique(patients, return_inverse=True)
    split = np.random.default_rng(42).permutation(len(people)) % 5
    counts = np.bincount(groups * 3 + y)
    weights = 1 / counts[groups * 3 + y]
    models = []
    for fold in range(5):
        use = split[groups] != fold
        target = y[use] == 2
        w = weights[use].copy()
        for c in (0, 1, 2):
            ix = y[use] == c
            w[ix] *= use.sum() * (0.5 if c == 2 else 0.25) / w[ix].sum()
        a = x[use]
        center = np.median(a, axis=0)
        scale = np.maximum(0.001, np.percentile(a, 75, axis=0) - np.percentile(a, 25, axis=0))
        data = np.clip((a - center) / scale, -4, 4)
        coefficients = []
        for mask in (
            np.array([n not in ("early_rr", "late_rr", "rr_sum", "surrounding") for n in NAMES]),
            np.ones(len(NAMES), bool),
        ):
            model = LogisticRegression(C=0.05, max_iter=500).fit(data[:, mask], target, sample_weight=w)
            coef = np.zeros(len(NAMES))
            coef[mask] = model.coef_[0]
            coefficients.append(np.r_[model.intercept_, coef])
        models.append(dict(center=center, scale=scale, coef=coefficients))
    return dict(models=models, patients=people, counts=np.bincount(y), names=NAMES)


def transfer(x, ok, model):
    if model["names"] != NAMES or x.shape != (len(ok), len(NAMES)) or len(model["models"]) != 5:
        raise ValueError("Invalid transfer model or features")
    predictions = []
    for m in model["models"]:
        a = np.clip((x - np.asarray(m["center"])) / m["scale"], -4, 4)
        weights = np.asarray(m["coef"])
        predictions.append(expit(a @ weights[:, 1:].T + weights[:, 0]))
    votes = np.array(predictions)
    return dict(
        zip(DIRECT, x.T[: len(DIRECT)], strict=True),
        ok=ok,
        shape_floor=votes[:, :, 0].min(0),
        joint_floor=votes[:, :, 1].min(0),
        shape_mean=votes[:, :, 0].mean(0),
        joint_mean=votes[:, :, 1].mean(0),
    )
