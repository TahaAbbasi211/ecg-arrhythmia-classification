"""Four patient-held-out fits and a separate refit for frozen evaluation."""

import json
import numpy as np
import wfdb
from threadpoolctl import threadpool_limits
from scripts.ns_train import data
from scripts.r_signals import inputs
from scripts.train_v3 import export_model_json
from scripts.verify_assets import digest
from src import batch, pipeline
from src.datasets import acquire, spec
from src.research import REPORT, RUN, save
from src.vf_guard import LABELS, design, fit


def noise_features(key):
    r = wfdb.rdrecord(spec("nstdb")["path"] + "/" + key, physical=False)
    if r.fs != 360:
        raise ValueError("Unexpected noise rate")
    rows = []
    for signal in r.d_signal.T:
        values = inputs(signal.astype(float) / 200.0, pipeline.load_model())
        rows.append(design(values["f"], values["z"]))
    return np.concatenate(rows)


def train():
    acquire("nstdb", offline=True)
    noise = {k: noise_features(k) for k in ("ma", "em")}
    print("Noise", {k: len(v) for k, v in noise.items()}, flush=True)
    d = data()
    z = np.load(RUN / "r-input.npy")
    x = np.column_stack((np.load(RUN / "ns-x.npy"), z[:, :3], z[:, 14:]))
    y = d["y"]
    nx = np.concatenate(list(noise.values()))
    scores = np.full((len(y), 5), np.nan)
    folds = []
    for i in [0, 1, 2, 3, None]:
        test = d["fold"] == i if i is not None else np.zeros(len(y), bool)
        tr = (~test) & (y != 4)
        train_ids, test_ids = np.unique(d["id"][tr]), np.unique(d["id"][test])
        if set(train_ids) & set(test_ids):
            raise ValueError("Subject leakage")
        print("Fit", i, np.bincount(y[tr]), flush=True)
        model = fit(np.concatenate([x[tr], nx]), np.r_[y[tr], np.full(len(nx), 5)])
        if i is None:
            break
        scores[test] = model.predict_proba(x[test])
        folds.append(
            dict(fold=i, train=train_ids, test=test_ids, counts=np.bincount(y[tr], minlength=6))
        )
        print("Done", i, flush=True)
    if not np.isfinite(scores).all():
        raise ValueError("Missing scores")
    np.save(RUN / "vf-oof.npy", scores)
    obj = export_model_json(model, "hgb", [1] * 5, decimals=18)
    obj.update(
        feature_count=x.shape[1],
        n_classes=5,
        labels=LABELS,
        baseline=model._baseline_prediction[0].tolist(),
    )
    file = RUN / "vf-model.json"
    file.write_text(json.dumps(obj, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    obj = json.loads(file.read_text())
    error = 0.0
    for start in range(0, len(x), 16384):
        block = x[start : start + 16384]
        expected = model.predict_proba(block)
        actual = batch.predict(obj, block)[:, :5]
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
        error = max(error, np.max(abs(actual - expected)))
    save(
        REPORT / "vf-training.json",
        dict(
            labels=LABELS,
            folds=folds,
            noise={k: len(v) for k, v in noise.items()},
            counts=np.bincount(y),
            sha256=digest(file),
            rows=len(x),
            max_error=error,
        ),
    )
    print("Export", error, flush=True)


if __name__ == "__main__":
    with threadpool_limits(2):
        train()
