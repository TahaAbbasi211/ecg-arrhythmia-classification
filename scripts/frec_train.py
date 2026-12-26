"""Patient-disjoint F recovery training and matched ablations."""

import argparse
import time
import numpy as np
import torch
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from scripts.ns_train import data
from src.research import RUN, REPORT, save
from src.f_recall import inputs, predict, restore, train

CONFIG = dict(
    full={},
    replicate=dict(seed=73),
    uniform=dict(attention=False),
    single=dict(multitask=False),
    unit=dict(cost=False),
)


def prepare(d):
    with np.load(RUN / "p-development.npz") as f:
        beats = f["b"]
    features = np.load(RUN / "fusion-x.npy", mmap_mode="r")
    w = np.empty((len(beats), 12, 27), np.float32)
    x = np.empty((len(beats), 102), np.float32)
    for rec in np.unique(d["rec"]):
        j = d["rec"] == rec
        w[j], x[j] = inputs(beats[j], features[j])
    return w, x


def fit(name, d, w, x):
    y = d["y"]
    patient = d["id"]
    normal = np.load(RUN / "vf-oof.npy").argmax(1) == 0
    scores = np.full((len(y), 2), np.nan, np.float32)
    folds = []
    for part in (0, 1, 2, 3, None):
        start = time.perf_counter()
        test = d["fold"] == part if part is not None else np.zeros(len(y), bool)
        tr = ~test & (y != 4)
        if set(patient[tr]) & set(patient[test]):
            raise ValueError("Patient leakage")
        state = train(w[tr], x[tr], y[tr], patient[tr], **CONFIG[name])
        net = restore(state)
        row = dict(
            fold=part,
            train=np.unique(patient[tr]),
            test=np.unique(patient[test]),
            counts=np.bincount(y[tr], minlength=6),
            loss=state["history"],
        )
        if part is None:
            file = RUN / f"frec-{name}.pt"
            torch.save(state, file)
            saved = torch.load(file, map_location="cpu", weights_only=True)
            np.testing.assert_array_equal(
                predict(net, state, w[normal], x[normal]),
                predict(restore(saved), saved, w[normal], x[normal]),
            )
        else:
            scores[test] = predict(net, state, w[test], x[test])
            valid = normal & test & (y != 4)
            row["AP"] = average_precision_score(y[valid] == 3, scores[valid, 0])
        folds.append(row)
        print(name, part, round(time.perf_counter() - start, 1), row.get("AP"), flush=True)
    if not np.isfinite(scores).all():
        raise ValueError("Missing validation scores")
    np.save(RUN / f"frec-{name}.npy", scores)
    valid = normal & (y != 4)
    save(
        REPORT / f"frec-{name}.json",
        dict(
            torch=str(torch.__version__),
            parameters=sum(p.numel() for p in net.parameters()),
            options={k: state[k] for k in ("seed", "attention", "multitask", "cost")},
            folds=folds,
            AP=average_precision_score(y[valid] == 3, scores[valid, 0]),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", choices=CONFIG)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(1):
        d = data()
        w, x = prepare(d)
        print("Input windows", len(w), flush=True)
        for name in parser.parse_args().models:
            fit(name, d, w, x)
