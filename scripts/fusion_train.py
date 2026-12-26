"""Train binary F specialists and mine false positives inside each patient split."""

import json
from itertools import combinations
import numpy as np
from threadpoolctl import threadpool_limits
from scripts.ns_train import data
from scripts.p_export_controls import binary_model
from scripts.verify_assets import digest
from src.fusion import fit, qrs_features
from src.ns_rhythm import predict
from src.research import REPORT, RUN, save


def partition(d, folds):
    m = np.isin(d["fold"], folds)
    if set(d["id"][m]) & set(d["id"][~m]):
        raise ValueError("Patient leakage")
    return m


def train():
    d = data()
    z = np.load(RUN / "r-input.npy")
    with np.load(RUN / "p-development.npz") as f:
        beats = f["b"]
    x = np.empty((len(z), 114), np.float32)
    for rec in np.unique(d["rec"]):
        k = d["rec"] == rec
        x[k] = qrs_features(beats[k], z[k])
    np.save(RUN / "fusion-x.npy", x)
    y = d["y"]
    ids = d["id"]
    inner = np.full((4, len(y)), np.nan)
    folds = range(4)
    for i, j in combinations(folds, 2):
        held = partition(d, [i, j])
        m = fit(x[~held], y[~held], ids[~held])
        for a, b in [(i, j), (j, i)]:
            k = d["fold"] == b
            inner[a, k] = m.predict_proba(x[k])[:, 1]
        print("Mining", i, j, flush=True)
    outputs = {}
    meta = {}
    for name, width in [("evidence", 54), ("qrs", 114), ("mined", 114)]:
        u = x[:, :width]
        score = np.full(len(y), np.nan)
        for i in folds:
            held = partition(d, [i])
            hard = inner[i, ~held] if name == "mined" else None
            m = fit(u[~held], y[~held], ids[~held], hard)
            score[held] = m.predict_proba(u[held])[:, 1]
            print(name, i, flush=True)
        if not np.isfinite(score).all():
            raise ValueError("Incomplete scores")
        outputs[name] = score
        np.save(RUN / f"fusion-{name}.npy", score)
        m = fit(u, y, ids, outputs["qrs"] if name == "mined" else None)
        path = RUN / f"fusion-{name}.json"
        path.write_text(
            json.dumps(binary_model(m), allow_nan=False, separators=(",", ":")), encoding="utf-8"
        )
        exported = json.loads(path.read_text())
        actual = np.concatenate([predict(exported, block) for block in np.array_split(u, 20)])
        expected = m.predict_proba(u)[:, 1]
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
        meta[name] = dict(
            width=width, sha256=digest(path), max_error=abs(actual - expected).max(), rows=len(y)
        )
        print(meta[name], flush=True)
    save(
        REPORT / "fusion-training.json",
        dict(
            models=meta,
            folds=[
                dict(
                    fold=i,
                    patients=np.unique(ids[d["fold"] == i]),
                    counts=np.bincount(y[d["fold"] == i], minlength=6),
                )
                for i in folds
            ],
        ),
    )


if __name__ == "__main__":
    with threadpool_limits(2):
        train()
