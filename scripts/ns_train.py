"""Compare short, extended and adaptive rhythm specialists on the same patient folds."""

import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.metrics import average_precision_score
from src.ns_rhythm import WIDTHS, features, fit_model
from src.research import REPORT, RUN, save


def data():
    with np.load(RUN / "p-development.npz") as archive:
        d = {k: archive[k] for k in ("scores", "y", "subjects", "rec", "fold", "missed", "records")}
    d["id"] = d["subjects"][d["rec"]]
    if set(d["fold"]) != set(range(4)) or len(set(d["id"])) != 54:
        raise ValueError("Invalid development population")
    for key in np.unique(d["id"]):
        if len(set(d["fold"][d["id"] == key])) != 1:
            raise ValueError("Patient leakage")
    return d


def train():
    d = data()
    z = np.load(RUN / "r-input.npy")
    with np.load(RUN / "p-context.npz") as archive:
        f = archive["f"]
    x = np.empty((len(f), WIDTHS["adaptive"]), np.float32)
    for i in np.unique(d["rec"]):
        ids = d["rec"] == i
        x[ids] = features(f[ids], z[ids])
    np.save(RUN / "ns-x.npy", x)
    y = d["y"]
    result = {}
    for name, width in WIDTHS.items():
        pred = np.full(len(y), np.nan)
        rows = []
        for fold in range(4):
            test = d["fold"] == fold
            tr = (~test) & (y < 2)
            model = fit_model(x[tr, :width], y[tr], d["id"][tr])
            pred[test] = model.predict_proba(x[test, :width])[:, 1]
            rows.append(
                dict(
                    fold=fold,
                    train=np.unique(d["id"][tr]),
                    test=np.unique(d["id"][test]),
                    counts=np.bincount(y[tr]),
                )
            )
            print(name, fold, flush=True)
        if not np.isfinite(pred).all():
            raise ValueError("Incomplete OOF")
        np.save(RUN / f"ns-{name}.npy", pred)
        ap = {}
        for db in ("mitdb", "incartdb"):
            subset = np.char.startswith(d["id"], db + "-") & (y < 2)
            ap[db] = average_precision_score(y[subset], pred[subset])
        result[name] = dict(width=width, ap=ap, folds=rows)
        print(name, ap, flush=True)
        save(REPORT / "ns-training.json", result)


if __name__ == "__main__":
    with threadpool_limits(1):
        train()
