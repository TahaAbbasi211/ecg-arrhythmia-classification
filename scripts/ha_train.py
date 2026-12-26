"""Train two-stage classifiers on grouped development and European ST-T data."""

import json
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from scripts.p_export_controls import binary_model
from scripts.verify_assets import digest
from src.domain_review import views, calibration_inputs, combine, MODES, estimate
from src.ns_rhythm import predict
from src.research import REPORT, RUN, save


def weight(patient):
    _, idx, counts = np.unique(patient, return_inverse=True, return_counts=True)
    w = 1 / np.sqrt(counts[idx])
    return w / w.mean()


def train(data):
    a, d, y, patient, fold = [data[k] for k in ("a", "d", "y", "patient", "fold")]
    raw = np.zeros((len(a), 3, 2))
    checkpoints = []
    for j, x in enumerate(views(a)):
        pair = []
        for stage in range(2):
            family = np.isin(y, [2, 3])
            target = family if stage == 0 else y == 3
            mask = family if stage == 1 else np.ones(len(y), bool)
            for part in (0, 1, 2, 3, None):
                test = fold == part
                tr = mask & ~test
                if set(patient[tr]) & set(patient[test]):
                    raise ValueError("Patient leakage")
                w = weight(patient[tr])
                w *= np.where(target[tr], 6 if stage else 1, 1 if stage else 2)
                model = HistGradientBoostingClassifier(
                    max_iter=60,
                    max_leaf_nodes=(9, 7, 11)[j],
                    min_samples_leaf=18,
                    l2_regularization=2,
                    learning_rate=0.09,
                    early_stopping=False,
                    random_state=42 + j,
                )
                # Stratify the bootstrap by patient frequency and the current head.
                rng = np.random.default_rng(42 + 10 * j + stage)
                sample_ids = rng.choice(np.flatnonzero(tr), size=len(w) * 2, p=w / w.sum())
                model.fit(x[sample_ids], target[sample_ids])
                if part is None:
                    tree = binary_model(model)
                    sample = x[::9]
                    np.testing.assert_allclose(
                        predict(tree, sample), model.predict_proba(sample)[:, 1], atol=1e-10
                    )
                    pair.append(tree)
                else:
                    raw[test, j, stage] = model.predict_proba(x[test])[:, 1]
                print("expert", j, "stage", stage, "fold", part, flush=True)
        checkpoints.append(pair)
    file = RUN / "ha-models.json"
    file.write_text(json.dumps(checkpoints, separators=(",", ":"), allow_nan=False))
    np.save(RUN / "ha-raw.npy", raw)


def fit(s, d, y, patient, adaptive):
    w = weight(patient)
    mu = np.average(d, axis=0, weights=w)
    sd = np.maximum(0.02, np.average((d - mu) ** 2, axis=0, weights=w) ** 0.5)
    x = calibration_inputs(s, d, mu, sd, adaptive)
    model = LogisticRegression(C=0.08, max_iter=500).fit(x, y == 3, sample_weight=w)
    return dict(mean=mu, scale=sd, adaptive=adaptive, coef=model.coef_[0], bias=model.intercept_[0])


def calibrate(data, raw):
    d, y, p, g, f = [data[k] for k in ("d", "y", "p", "patient", "fold")]
    modes = {}
    for mode in MODES:
        s, _ = estimate(raw, mode)
        oof = np.empty(len(y))
        for part in (0, 1, 2, 3, None):
            test = f == part
            tr = ~test
            cal = fit(s[tr], d[tr], y[tr], g[tr], mode != "global")
            if part is None:
                break
            oof[test] = combine(raw[test], d[test], cal, mode)[0]
        modes[mode] = dict(
            cal=cal, ap=average_precision_score(y == 3, oof), brier=np.mean((oof - (y == 3)) ** 2)
        )
        print(mode, modes[mode]["ap"], modes[mode]["brier"], flush=True)
        np.save(RUN / f"ha-{mode}.npy", oof)
    keys = {k: int(f[g == k][0]) for k in np.unique(g)}
    report = dict(
        models=digest(RUN / "ha-models.json"),
        version=sklearn.__version__,
        counts=np.bincount(y, minlength=6),
        folds=keys,
        modes=modes,
        parent=digest(REPORT / "cp-frozen.json"),
    )
    save(RUN / "ha-training.json", report)


if __name__ == "__main__":
    with threadpool_limits(2):
        data = dict(np.load(RUN / "ha-cache.npz"))
        train(data)
        calibrate(data, np.load(RUN / "ha-raw.npy"))
