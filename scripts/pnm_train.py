"""Train artifact, V retention and normal-beat classifiers on the 715 historical patients."""

from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from scripts.avd_train import export
from scripts.pnm_cache import load, split, REPORT, digest, CACHE
from src.pnm_features import FIELDS
from src.research import save
from src.lqr_policy import model_score

MODEL = REPORT / "pnm-trees.json"
TASKS = ("ventricular", "normal", "artifact")


def dataset(keys):
    values = []
    for k in keys:
        d = load(k)
        values.append([d["x"], d["ref36"], d["ref54"], np.repeat(k, len(d["peaks"]))])
    return tuple(map(np.concatenate, zip(*values, strict=True)))


def fit(x, y, owner):
    models = {}
    predictions = []
    for name, c in zip(TASKS, (2, 0, 5), strict=True):
        target = y == c
        _, ids, count = np.unique(
            np.char.add(owner, target.astype(str)), return_inverse=True, return_counts=True
        )
        weights = 1 / np.sqrt(count[ids])
        for label in (True, False):
            m = target == label
            weights[m] *= 0.5 * len(weights) / weights[m].sum()
        clf = HistGradientBoostingClassifier(
            learning_rate=0.085,
            max_iter=90,
            max_leaf_nodes=15,
            min_samples_leaf=18,
            l2_regularization=2,
            early_stopping=False,
            random_state=17,
        )
        clf.fit(x, target, sample_weight=weights)
        model = export(clf)
        test = x[:: max(1, len(x) // 3000)]
        np.testing.assert_allclose(model_score(test, model), clf.decision_function(test), atol=1e-10)
        model.update(positive=int(target.sum()), donors=len(np.unique(owner[target])))
        models[name] = model
        predictions.append(clf.decision_function)
    return models, predictions


def sources():
    files = [
        Path(n)
        for n in (
            "scripts/pnm_cache.py",
            "src/pnm_features.py",
            "src/lqr_features.py",
            "src/lqr_policy.py",
            "src/avd.py",
            "scripts/avd_train.py",
            "scripts/pnm_train.py",
        )
    ]
    files.extend(REPORT / n for n in ("lqr-results.json", "lqr-replication.json"))
    return {f.as_posix(): digest(f) for f in files}


def run():
    parts = split()
    if [len(d) for d in parts.values()] != [1, 210, 715] or len(set().union(*parts.values())) != 926:
        raise ValueError("Invalid training split")
    keys = parts["training"]
    x, a, b, owner = dataset(keys)
    good = (a == b) & np.isin(a, [0, 1, 2, 5])
    folds = {k: i % 5 for i, k in enumerate(sorted(keys))}
    group = np.array([folds[k] for k in owner])
    cv = np.zeros((len(a), 3))
    for fold in range(5):
        use = good & (group != fold)
        _, predict = fit(x[use], a[use], owner[use])
        cv[group == fold] = np.column_stack([f(x[group == fold]) for f in predict])
        print(fold, (group == fold).sum(), flush=True)
    models, predict = fit(x[good], a[good], owner[good])
    save(
        MODEL,
        dict(
            models=models, fields=FIELDS, sources=sources(), examples=int(good.sum()), patients=len(keys)
        ),
    )
    for name, rows in parts.items():
        w, c, d, k = dataset(rows)
        z = np.column_stack([f(w) for f in predict])
        np.savez(
            CACHE / f"grid-{name}.npz",
            x=w,
            a=c,
            b=d,
            owner=k,
            z=z,
            cv=cv if name == "training" else z,
            version=digest(MODEL),
        )
        print(name, len(w), flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
