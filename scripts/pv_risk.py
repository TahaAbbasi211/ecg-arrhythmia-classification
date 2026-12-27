"""Freeze a supplemental noise score with record-held-out control thresholds."""

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from scripts.pv_cache import cache_file
from scripts.pv_base import DEV, metadata
from scripts.verify_assets import digest
from src.peak_risk import predict, possible
from src.peak_validation import distance
from src.research import REPORT, save


def dev():
    data = []
    for j, key in enumerate(metadata(DEV)):
        with np.load(cache_file(DEV, key)) as row:
            # Training labels are credible only near a reference. Never use
            # this distance in any feature, decision or predicted score.
            keep = distance(row["p"], row["times"]) <= 720
            data.append((row["x"][keep], row["y"][keep], row["base"][keep], np.full(keep.sum(), j)))
    return tuple(map(np.concatenate, zip(*data, strict=True)))


def fit(x, y, patient):
    _, index, n = np.unique(patient, return_inverse=True, return_counts=True)
    target = y == 5
    w = np.where(target, 8.0, 1.0) / n[index]
    clf = GradientBoostingClassifier(
        n_estimators=60,
        max_depth=3,
        min_samples_leaf=40,
        learning_rate=0.1,
        random_state=42,
        init="zero",
    )
    clf.fit(x, target, sample_weight=w / w.mean())
    trees = []
    for estimator in clf.estimators_[:, 0]:
        t = estimator.tree_
        trees.append(
            [
                t.children_left,
                t.children_right,
                t.feature,
                t.threshold,
                t.value[:, 0, 0] * clf.learning_rate,
            ]
        )
    model = dict(bias=0.0, depth=3, trees=trees)
    np.testing.assert_allclose(predict(x, model), clf.predict_proba(x)[:, 1], atol=1e-10)
    return model


def train():
    x, y, b, patient = dev()
    use = (b == 2) & possible(x)
    pred = np.zeros(len(y))
    for j in range(4):
        held = patient % 4 == j
        model = fit(x[~held], y[~held], patient[~held])
        pred[held] = predict(x[held], model)
    controls = use & (y != 5)
    limit = float(max(0.90, pred[controls].max() + 0.02))
    selected = use & (pred > limit)
    return dict(
        parent=digest(REPORT / "pv-frozen.json"),
        model=dict(fit(x, y, patient), threshold=limit),
        diagnostics=dict(
            controls=int(controls.sum()),
            examples=len(y),
            unmatched=int((y == 5).sum()),
            excluded=int(selected.sum()),
            patients=len(np.unique(patient[selected])),
            lost=int((selected & (y != 5)).sum()),
        ),
    )


if __name__ == "__main__":
    result = train()
    save(REPORT / "pv-risk.json", result)
    print(result["diagnostics"], result["model"]["threshold"])
