"""Patient-grouped training and portable numeric export of the NPR ensemble."""

import numpy as np
from pathlib import Path
import json
from threadpoolctl import threadpool_limits
from sklearn.ensemble import HistGradientBoostingClassifier
from scripts.lqr_train import pair
from scripts.avd_train import export
from scripts.npr_cache import read, groups, REPORT, CACHE, digest
from src.npr import FIELDS, TASKS, features, model_score
from src.research import save

BANK = REPORT / "npr-templates.json"
MODEL = REPORT / "npr-trees.json"


def sources():
    files = [
        Path(n)
        for n in (
            "src/npr.py",
            "src/npr_features.py",
            "src/lqr.py",
            "src/lqr_features.py",
            "scripts/npr_cache.py",
            "scripts/npr_train.py",
            "scripts/lqr_train.py",
            "scripts/avd_train.py",
        )
    ]
    files.extend(REPORT / n for n in ("pnm-results.json", "pnm-confirmation-results.json"))
    return {f.as_posix(): digest(f) for f in files}


def templates(keys):
    bank = {name: dict(patients=[], vectors=[]) for name in ("ventricular", "normal")}
    for k in keys:
        d = read(k)
        stable = d["ref36"] == d["ref54"]
        for name, c in (("normal", 0), ("ventricular", 2)):
            mask = stable & (d["ref36"] == c)
            if name == "normal":
                mask[: len(d["x"])] = False
            ids = np.flatnonzero(mask)
            if len(ids):
                bank[name]["vectors"].append(pair(d["d"][ids]))
                bank[name]["patients"].append(k)
    return bank


def read_bank():
    bank = json.loads(BANK.read_text())["bank"]
    for row in bank.values():
        row["vectors"] = np.asarray(row["vectors"], np.float32)
    return bank


def dataset(keys, bank):
    rows = []
    for k in keys:
        d = read(k)
        n = len(d["x"])
        x = features(d["x"], d["d"][:n], k, bank)
        rows.append((x, d["ref36"][:n], d["ref54"][:n], np.repeat(k, n)))
    return tuple(map(np.concatenate, zip(*rows, strict=True)))


def train(x, y, owner, seed):
    # Cap long episodes within patient and label, then balance the binary tasks.
    rng = np.random.default_rng(seed)
    _, inv, counts = np.unique(
        np.char.add(owner, y.astype(str)), return_inverse=True, return_counts=True
    )
    mask = rng.random(len(y)) < np.minimum(1, 140 / counts[inv])
    x, y, owner = x[mask], y[mask], owner[mask]
    trees = {}
    native = []
    for task in TASKS:
        use = np.isin(y, [0, 1]) if task == "supraventricular" else np.ones(len(y), bool)
        target = {
            "beat": np.isin(y, [0, 1, 2]),
            "normal": y == 0,
            "supraventricular": y == 1,
            "ventricular": y == 2,
        }[task][use]
        _, inv, counts = np.unique(
            np.char.add(owner[use], target.astype(str)), return_inverse=True, return_counts=True
        )
        weights = 1 / np.sqrt(counts[inv])
        for cls in (True, False):
            m = target == cls
            weights[m] *= 0.5 * len(weights) / weights[m].sum()
        clf = HistGradientBoostingClassifier(
            max_iter=70,
            max_leaf_nodes=12,
            min_samples_leaf=14,
            learning_rate=0.09,
            l2_regularization=2,
            random_state=seed,
            early_stopping=False,
        )
        clf.fit(x[use], target, sample_weight=weights)
        tree = export(clf)
        test = x[:: max(1, len(x) // 1500)]
        np.testing.assert_allclose(model_score(test, tree), clf.decision_function(test), atol=1e-10)
        tree.update(
            examples=len(target),
            positives=int(target.sum()),
            positive_patients=len(np.unique(owner[use][target])),
        )
        native.append(clf)
        trees[task] = tree
    return trees, native


def run():
    parts = groups()
    save(BANK, dict(bank=templates(parts["training"]), sources=sources()))
    bank = read_bank()
    print({k: len(v["patients"]) for k, v in bank.items()}, flush=True)
    data = {name: dataset(rows, bank) for name, rows in parts.items()}
    x, a, b, owner = data["training"]
    good = (a == b) & np.isin(a, [0, 1, 2, 5])
    print("training", len(x), np.unique(a[good], return_counts=True), flush=True)
    folds = {k: i % 3 for i, k in enumerate(sorted(parts["training"]))}
    idx = np.array([folds[k] for k in owner])
    models = []
    pred = {name: [] for name in parts}
    for i in range(3):
        use = good & (idx != i)
        trees, native = train(x[use], a[use], owner[use], 41 + i)
        models.append(trees)
        for name, (w, *_) in data.items():
            pred[name].append(np.column_stack([clf.decision_function(w) for clf in native]))
        print(i, flush=True)
    save(MODEL, dict(models=models, fields=FIELDS, sources=sources(), bank=digest(BANK)))
    for name, (x, a, b, k) in data.items():
        np.savez(
            CACHE / f"grid-{name}.npz", x=x, a=a, b=b, k=k, z=np.stack(pred[name]), version=digest(MODEL)
        )


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
