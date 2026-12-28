"""Export one patient-excluded ensemble in portable form for offline review."""

from pathlib import Path
import numpy as np
from scripts.encoder_lopo import bank, inner_split, fit, SEED, protocol
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.encoder_rank import calibrate, gates
from src.research import REPORT, RUN, save
from scripts.tg_report import write

EXAMPLE = "svdb-852"


def refit(held):
    x, y, ids = bank()
    for j, (train, val) in enumerate(inner_split(ids, held)):
        if held in train or held in val:
            raise ValueError("Patient overlap")
        clf, width, _ = fit(x, y, ids, train, "full", SEED + j)
        vi = np.concatenate([ids[k] for k in val])
        limits = calibrate(clf.predict_proba(x[vi, :width])[:, 1], y[vi], gates(x[vi]))
        yield clf, limits


def export(clf):
    trees = []
    for estimator in clf.estimators_:
        t = estimator.tree_
        trees.append(
            dict(
                feature=t.feature,
                left=t.children_left,
                right=t.children_right,
                threshold=t.threshold,
                score=t.value[:, 0, 1],
            )
        )
    return trees


def predict(x, models):
    strata = gates(x)
    values = []
    margins = []
    for model in models:
        prob = np.zeros(len(x))
        for tree in model["trees"]:
            for j, row in enumerate(x):
                i = 0
                while tree["left"][i] != -1:
                    feature = tree["feature"][i]
                    i = (
                        tree["left"][i]
                        if float(row[feature]) <= tree["threshold"][i]
                        else tree["right"][i]
                    )
                prob[j] += tree["score"][i]
        prob /= len(model["trees"])
        values.append(prob)
        margins.append(prob - np.asarray(model["limits"])[strata])
    return np.mean(values, axis=0), np.min(margins, axis=0)


if __name__ == "__main__":
    cfg = read("encoder-folds")
    if cfg["protocol"] != protocol():
        raise ValueError("Changed LOPO protocol")
    models = [dict(trees=export(clf), limits=limits) for clf, limits in refit(EXAMPLE)]
    x, _, ids = bank()
    with np.load(RUN / f"encoder-fold-{EXAMPLE}.npz") as r:
        np.testing.assert_allclose(predict(x[ids[EXAMPLE]], models), r["full"], atol=1e-10)
    path = REPORT / "encoder-review.json"
    write(path, dict(excluded=EXAMPLE, models=models))
    sources = [
        path,
        REPORT / "encoder-folds.json",
        Path("scripts/encoder_export.py"),
        Path("src/encoder_exploratory.py"),
    ]
    save(REPORT / "encoder-review-sources.json", {p.as_posix(): digest(p) for p in sources})
