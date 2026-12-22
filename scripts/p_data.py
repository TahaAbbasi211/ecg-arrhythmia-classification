"""Detector-centered windows for development only. No test labels used here."""

from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import wfdb

from scripts.s_data import detected
from scripts.s_incart import identity
from scripts.train_v3 import DS1
from scripts.verify_assets import verify
from src import batch, pipeline
from src.datasets import spec, acquire
from src.research import CFG, RUN, fit
from src.grouped import folds
from scripts.s_study import development_data


def prepare():
    verify()
    d = development_data()
    model = pipeline.load_model()
    rows = []
    for db, keys in [("mitdb", list(map(str, DS1))), ("incartdb", spec("incartdb")["records"])]:
        acquire(db, offline=True)
        for key in keys:
            subject = key
            if db == "incartdb":
                header = wfdb.rdheader(str(Path(spec(db)["path"]) / key))
                subject = identity(header.comments)
            x, y, missed, b = detected(db, key, windows=True)
            if db == "mitdb":
                idx = d["dg"] == int(key)
                np.testing.assert_array_equal(y, d["dy"][idx])
                np.testing.assert_allclose(x, d["dx"][idx], atol=1e-10)
            rows.append(
                dict(
                    x=x,
                    y=y,
                    missed=missed,
                    b=b.astype("float32"),
                    record=key,
                    subject=db + "-" + subject,
                )
            )
            print(db, key, flush=True)
    records, subjects, missed = [np.array([r[k] for r in rows]) for k in ("record", "subject", "missed")]
    if len(set(subjects)) != 54 or len(set(records)) != 97:
        raise ValueError("Check patient identities")
    x = np.vstack([r["x"] for r in rows])
    y = np.concatenate([r["y"] for r in rows])
    b = np.vstack([r["b"] for r in rows])
    rec = np.repeat(np.arange(len(rows)), [len(r["y"]) for r in rows])
    # Preserve the MIT-BIH folds, then assign additional subjects independently.
    fold = np.full(len(y), -1)
    scores = np.zeros((len(y), 3))
    for i, (tr, va) in enumerate(folds(d["y"], d["g"], 4)):
        test = np.isin(records[rec], np.unique(d["g"][va]).astype(str))
        fold[test] = i
        scores[test] = fit(d["x"][tr], d["y"][tr]).predict_proba(x[test]) * CFG["weights"][:3]
    extra = np.flatnonzero(rec >= len(DS1))
    for i, (_, va) in enumerate(folds(y[extra], subjects[rec[extra]], 4)):
        fold[extra[va]] = i
    scores[extra] = batch.predict(model["model"], x[extra])[:, :3] * CFG["weights"][:3]
    if (fold < 0).any() or any(len(set(fold[subjects[rec] == k])) != 1 for k in set(subjects)):
        raise ValueError("Cross-fold overlap")
    np.savez(
        RUN / "p-development.npz",
        x=x.astype("float32"),
        y=y,
        b=b,
        rec=rec,
        records=records,
        subjects=subjects,
        missed=missed,
        fold=fold,
        scores=scores,
    )
    print("ready", len(y), np.bincount(y), flush=True)


if __name__ == "__main__":
    with threadpool_limits(2):
        prepare()
