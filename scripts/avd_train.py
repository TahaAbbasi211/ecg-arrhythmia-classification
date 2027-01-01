"""Train two patient-balanced tree ensembles on the historical cohort only."""

from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from scripts.avd_cache import load, development, digest, REPORT, targets, CACHE
from src.research import save
from src.avd import FIELDS, logits


def samples(keys):
    rng = np.random.default_rng(1284)
    rows = []
    for k in keys:
        d = load(k)
        x, q, y, b = (d[n] for n in ("x", "types", "ref36", "ref54"))
        # Use unequivocal scored events only. Bound the number of examples
        # of each kind per patient so long artifact episodes cannot dominate.
        good = (y == b) & np.isin(y, [0, 1, 2, 5])
        for kind in (0, 2, 4, 5, 6):
            for positive in (False, True):
                ix = np.flatnonzero(good & (q == kind) & ((y == 2) == positive))
                if not len(ix):
                    continue
                count = min(len(ix), 300 if kind == 2 or positive else 100)
                use = np.sort(rng.choice(ix, count, replace=False))
                rows.append((x[use], y[use], np.full(count, 1 / np.sqrt(count)), np.repeat(k, count)))
    return tuple(map(np.concatenate, zip(*rows, strict=True)))


def export(clf):
    trees = []
    for (tree,) in clf._predictors:
        nodes = tree.nodes
        trees.append(
            np.column_stack(
                [nodes[n] for n in ("feature_idx", "num_threshold", "left", "right", "value")]
            )
        )
    return dict(bias=float(clf._baseline_prediction.item()), trees=trees)


def train(x, y, weight, people):
    models = {}
    native = {}
    for name, ix in (("retain", x[:, -1] == 2), ("recover", x[:, -1] != 2)):
        features = x[ix]
        true = y[ix] == 2
        w = weight[ix].copy()
        for cls in (True, False):
            m = true == cls
            w[m] *= 0.5 * len(w) / w[m].sum()
        clf = HistGradientBoostingClassifier(
            max_iter=100,
            learning_rate=0.085,
            max_leaf_nodes=15,
            min_samples_leaf=24,
            early_stopping=False,
            l2_regularization=2,
            random_state=21,
        )
        clf.fit(features, true, sample_weight=w)
        model = export(clf)
        test = features[:: max(1, len(features) // 4000)]
        np.testing.assert_allclose(logits(test, model), clf.decision_function(test), atol=1e-10)
        model.update(
            examples=len(true),
            positive=true.sum(),
            patients=len(np.unique(people[ix])),
            positive_patients=len(np.unique(people[ix][true])),
        )
        print(name, len(true), true.sum(), model["patients"], flush=True)
        models[name] = model
        native[name] = clf
    return models, native


def score_cache(native):
    # Reuse the fitted estimators for the large development grid.
    # Independent evaluation runs the numeric export.
    version = digest(REPORT / "avd-trees.json")
    for k in targets() | development():
        d = load(k)
        x = d["x"]
        z = np.empty(len(x))
        for name, ix in (("retain", d["types"] == 2), ("recover", d["types"] != 2)):
            if ix.any():
                z[ix] = native[name].decision_function(x[ix])
        np.savez(CACHE / f"score-{k}.npz", score=z, version=version)


def sources():
    files = [
        Path("src/avd.py"),
        Path("scripts/avd_train.py"),
        Path("src/avd_features.py"),
        Path("scripts/avd_cache.py"),
        REPORT / "cld-frozen.json",
        REPORT / "cld-results.json",
        REPORT / "cld-second.json",
    ]
    return {f.as_posix(): digest(f) for f in files}


if __name__ == "__main__":
    data = samples(development())
    models, native = train(*data)
    save(REPORT / "avd-trees.json", dict(models=models, fields=FIELDS, sources=sources()))
    score_cache(native)
