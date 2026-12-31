"""Train on prior recovery timelines and freeze region-specific risk thresholds."""

from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from scripts.acp_cache import cache
from scripts.dro_report import read
from scripts.lpr_audit import labels
from scripts.rsn_metrics import reference
from scripts.verify_assets import digest
from src.regime import observations, margin, evidence
from src.research import REPORT, save

EXCLUDED = "p03991"


def development():
    r = read("hvr-results")["records"]
    if set(r["development"]) & set(r["fresh"]):
        raise ValueError("Overlapping patients")
    return r["development"] | r["fresh"]


def sources():
    paths = [
        Path("src/regime.py"),
        Path("scripts/regime_train.py"),
        Path("src/hvr.py"),
        REPORT / "hvr-frozen.json",
        REPORT / "hvr-results.json",
    ]
    return {p.as_posix(): digest(p) for p in paths}


def examples(previous):
    for k, r in sorted(development().items()):
        if k == EXCLUDED or not r["36"]["adaptive"]["calls"][0]:
            continue
        with np.load(cache(k)) as f:
            (p, base), d = observations(dict(f), previous)
        if d["valid"].any():
            t, y = reference(k)
            d["truth"] = np.stack([labels(p, t, y, tol)[base == 1] for tol in (36, 54)])
            yield k, d


def train(rows, fit):
    data = []
    for k in fit:
        d = rows[k]
        y, z = d["truth"]
        mask = d["valid"] & (y != 4) & (y == z)
        data.append((d["x"][mask], y[mask] == 0, np.repeat(k, mask.sum())))
    x, y, g = [np.concatenate(v) for v in zip(*data, strict=True)]
    counts = Counter(zip(g, y, strict=True))
    w = np.array([counts[t] ** (-0.6) for t in zip(g, y, strict=True)])
    clf = HistGradientBoostingClassifier(
        max_leaf_nodes=9,
        max_iter=80,
        learning_rate=0.08,
        min_samples_leaf=12,
        l2_regularization=1.0,
        random_state=42,
        early_stopping=False,
    )
    clf.fit(x, y, sample_weight=w / w.mean())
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
    model = dict(
        columns=rows[fit[0]]["columns"],
        bias=clf._baseline_prediction.item(),
        trees=trees,
        counts=np.bincount(y.astype(int)),
        patients=sorted(set(g.tolist())),
    )
    np.testing.assert_allclose(margin(x, model), clf.decision_function(x), atol=1e-10)
    return model


def calibration(rows, model):
    maxima = {}
    unknown = {}
    for k, d in rows.items():
        score = evidence(d, model) + d["shift"]
        for dest, mask in ((maxima, (d["truth"] != 0) & (d["truth"] != 4)), (unknown, d["truth"] == 4)):
            unsafe = mask.any(0) & d["eligible"]
            if unsafe.any():
                dest[k] = [float(score[unsafe & (d["route"] == j)].max(initial=0)) for j in range(6)]

    def limits(groups):
        worst = np.max(list(groups), axis=0)
        return np.where(
            worst > 0, np.maximum([0.7, 0.7, 0.7, 0.5, 0.5, 0.6], np.ceil(worst * 100) / 100 + 0.02), 2.0
        )

    return dict(
        maxima=maxima,
        unknown=unknown,
        limits=limits(maxima.values()),
        strict=limits([*maxima.values(), *unknown.values()]),
    )


def fit_model(rows, previous):
    holdout = read("hvr-results")["records"]["fresh"]
    fit = [k for j, k in enumerate(sorted(rows)) if j % 4 and k not in holdout]
    model = train(rows, fit)
    validation = sorted(set(rows) - set(fit))
    cfg = calibration(rows, model)
    return dict(model=model, fit=fit, validation=validation, previous=previous, sources=sources(), **cfg)


if __name__ == "__main__":
    previous = read("hvr-frozen")
    frozen = fit_model(dict(examples(previous)), previous)
    print(frozen["limits"], frozen["strict"])
    save(REPORT / "regime-frozen.json", frozen)
