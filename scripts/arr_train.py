"""Train on normal-yield records and calibrate on disjoint surrogate patients."""

import numpy as np
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from scripts.arr_cache import split, cache
from src.arr import FIELDS
from src.arr_policy import margin
from src.research import REPORT, save


def dataset(role):
    rows = []
    for k in split()[role]:
        with np.load(cache(k)) as a:
            if a["role"].item() != role:
                raise ValueError("Patient split changed")
            y = a["y"]
            mask = y != 4
            rows.append((a["x"][mask], y[mask], np.repeat(k, mask.sum())))
    return tuple(np.concatenate(parts) for parts in zip(*rows, strict=True))


def train(fit, cal, label):
    x, y, patient = fit
    z, h, person = cal
    if set(patient) & set(person):
        raise ValueError("Calibration leakage")
    target = (y == label).astype(int)
    # Downweight high-volume patients within each binary class.
    _, idx, count = np.unique(patient + target.astype(str), return_inverse=True, return_counts=True)
    weight = 1 / np.sqrt(count[idx].clip(50, 6000))
    weight = weight / weight.mean()
    clf = HistGradientBoostingClassifier(
        max_iter=70,
        max_leaf_nodes=12,
        min_samples_leaf=55,
        learning_rate=0.09,
        l2_regularization=1.5,
        random_state=42,
        early_stopping=False,
    )
    clf.fit(x, target, sample_weight=weight)
    trees = []
    for layer in clf._predictors:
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
    model = dict(bias=float(clf._baseline_prediction.item()), trees=trees)
    logits = clf.decision_function(z)
    np.testing.assert_allclose(margin(z[:5000], model), logits[:5000], atol=1e-8)
    truth = (h == label).astype(int)
    reg = LogisticRegression(max_iter=500).fit(logits[:, None], truth)
    model.update(slope=float(reg.coef_.item()), offset=float(reg.intercept_.item()))
    stats = {}
    for name, p in (("raw", expit(logits)), ("scaled", reg.predict_proba(logits[:, None])[:, 1])):
        stats[name] = dict(
            brier=float(np.mean((p - truth) ** 2)),
            calibration_error=float(
                sum(abs((truth - p)[np.minimum((p * 10).astype(int), 9) == i].sum()) for i in range(10))
                / len(p)
            ),
        )
    stats.update(
        positives=int(truth.sum()),
        support=len(h),
        patients=len(set(person)),
        fit_support=len(y),
        fit_positive=int(target.sum()),
        fit_patients=len(set(patient)),
    )
    print(label, stats, flush=True)
    return dict(**model, calibration=stats)


if __name__ == "__main__":
    fit, cal = dataset("train"), dataset("calibration")
    cfg = dict(roles=split(), fields=FIELDS, s=train(fit, cal, 1), n=train(fit, cal, 0))
    save(REPORT / "arr-frozen.json", cfg)
