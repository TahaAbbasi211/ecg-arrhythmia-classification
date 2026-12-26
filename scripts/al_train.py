"""Patient-disjoint F ranking for active review. No evaluation labels are used."""

import json
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from scripts.dro_train import source
from scripts.ns_train import data
from scripts.shot_data import OUT
from scripts.dro_data import sha
from scripts.p_export_controls import binary_model
from scripts.verify_assets import digest
from src.ns_rhythm import predict, weighted_fit
from src.research import REPORT, RUN, save


def development():
    d = data()
    x = np.empty((len(d["y"]), 278), np.float32)
    valid = np.zeros(len(x), bool)
    visits = np.zeros(len(x), int)
    folder = OUT / "development"
    for row in json.loads((folder / "index.json").read_text()):
        path = folder / row["file"]
        if sha(path) != row["sha256"]:
            raise ValueError("Changed development file")
        with np.load(path) as a:
            idx = a["index"]
            np.testing.assert_array_equal(d["y"][idx], a["y"])
            if not (d["id"][idx] == row["patient"]).all():
                raise ValueError("Patient mismatch")
            x[idx] = a["x"]
            valid[idx] = a["valid"]
            np.add.at(visits, idx, 1)
    if not (visits == 1).all():
        raise ValueError("Incomplete coverage")
    return d, x, valid


def fit(x, y, p, seed):
    rng = np.random.default_rng(seed)
    ids = np.concatenate(
        [
            rng.choice(np.flatnonzero(y == k), min(int((y == k).sum()), limit), replace=False)
            for k, limit in ((0, 36000), (1, 3000), (2, 15000), (3, len(y)), (5, 4000))
        ]
    )
    rng.shuffle(ids)
    labels = y[ids]
    weights = np.zeros(len(ids))
    for k, mass in ((0, 0.45), (1, 0.05), (2, 0.27), (3, 0.19), (5, 0.04)):
        mask = labels == k
        _, ix, n = np.unique(p[ids][mask], return_inverse=True, return_counts=True)
        w = n[ix] ** -0.5
        weights[mask] = mass * len(ids) * w / w.sum()
    net = HistGradientBoostingClassifier(
        max_iter=85,
        max_leaf_nodes=15,
        min_samples_leaf=24,
        l2_regularization=3,
        learning_rate=0.085,
        early_stopping=False,
        random_state=seed,
    )
    weighted_fit(net, x[ids], (labels == 3).astype(int), weights)
    return net, dict(
        train=np.unique(p[ids]),
        counts=np.bincount(labels, minlength=6),
        positive=np.unique(p[ids][labels == 3]),
    )


def main():
    d, x, valid = development()
    extra = source()
    report = {}
    for name, seed, width in (("primary", 42, 150), ("exclude", 73, 278)):
        scores = np.full(len(x), np.nan)
        rows = []
        for part in (0, 1, 2, 3, None):
            test = d["fold"] == part if part is not None else np.zeros(len(x), bool)
            tr = valid & ~test & (d["y"] != 4)
            if name == "exclude":
                tr &= d["id"] != "mitdb-208"
            a, y, p = [
                np.concatenate([v, w])
                for v, w in zip((x[tr], d["y"][tr], d["id"][tr]), extra, strict=True)
            ]
            if set(p) & set(d["id"][test]):
                raise ValueError("Patient leakage")
            model, log = fit(a[:, :width], y, p, seed)
            log.update(fold=part, test=np.unique(d["id"][test]))
            if part is None:
                file = RUN / f"al-{name}.json"
                save(file, binary_model(model))
                check = predict(json.loads(file.read_text()), x[:4096])
                np.testing.assert_allclose(
                    check, model.predict_proba(x[:4096, :width])[:, 1], atol=1e-12, rtol=0
                )
                log["sha256"] = digest(file)
            else:
                scores[test] = model.predict_proba(x[test, :width])[:, 1]
            rows.append(log)
            print(name, part, log["counts"], flush=True)
        if not np.isfinite(scores).all():
            raise ValueError("Missing out-of-fold predictions")
        np.save(RUN / f"al-{name}.npy", scores)
        keep = valid & (d["y"] != 4)
        report[name] = dict(
            seed=seed,
            width=width,
            folds=rows,
            AP=average_precision_score(d["y"][keep] == 3, scores[keep]),
        )
    save(REPORT / "al-training.json", dict(version=sklearn.__version__, models=report))


if __name__ == "__main__":
    with threadpool_limits(2):
        main()
