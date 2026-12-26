"""Train only on matched V/F centers. Score all held-out detections for selection."""

import argparse
import time
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from scripts.ns_train import data
from scripts.fusion_train import partition
from src.research import REPORT, RUN, save
from src.vf_sequence import waveform
from src.vf_contrast import descriptors, train, restore, predict

CONFIG = dict(
    full={},
    replicate=dict(seed=73),
    global_only=dict(adaptive=False),
    random_only=dict(mining=False),
    bce_only=dict(contrast=False),
)


def inputs(d):
    with np.load(RUN / "p-development.npz") as f:
        b = f["b"]
    q = np.load(RUN / "fusion-x.npy", mmap_mode="r")
    waves = np.empty((len(q), 2, 96), np.float32)
    parts = []
    for i in np.unique(d["rec"]):
        ids = np.flatnonzero(d["rec"] == i)
        waves[ids] = waveform(b[ids])
        x = descriptors(q[ids])
        if not parts:
            aux = np.empty((len(q), x.shape[1]), np.float32)
        aux[ids] = x
        parts.append(len(ids))
    if sum(parts) != len(q):
        raise ValueError("Unaligned development arrays")
    return waves, aux


def fit(name, d, w, x):
    y = d["y"]
    scores = np.full(len(y), np.nan)
    folds = []
    for i in [0, 1, 2, 3, None]:
        start = time.perf_counter()
        test = partition(d, [i]) if i is not None else np.zeros(len(y), bool)
        tr = (~test) & np.isin(y, [2, 3])
        state = train(w[tr], x[tr], y[tr], d["id"][tr], **CONFIG[name])
        net = restore(state)
        if i is None:
            file = RUN / f"vfc-{name}.pt"
            torch.save(state, file)
            check = torch.load(file, map_location="cpu", weights_only=True)
            np.testing.assert_array_equal(
                predict(net, state, w[tr], x[tr]), predict(restore(check), check, w[tr], x[tr])
            )
        else:
            scores[test] = predict(net, state, w[test], x[test])
        folds.append(
            dict(
                fold=i,
                train=np.unique(d["id"][tr]),
                test=np.unique(d["id"][test]),
                counts=np.bincount(y[tr], minlength=4),
                history=state["history"],
            )
        )
        print(name, i, round(time.perf_counter() - start, 1), state["history"][-1], flush=True)
    if not np.isfinite(scores).all():
        raise ValueError("Missing out-of-fold predictions")
    np.save(RUN / f"vfc-{name}.npy", scores)
    save(
        REPORT / f"vfc-{name}.json",
        dict(
            torch=str(torch.__version__),
            folds=folds,
            parameters=sum(p.numel() for p in net.parameters()),
            options={k: state[k] for k in ("seed", "adaptive", "contrast", "mining")},
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", choices=CONFIG)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(1):
        d = data()
        w, x = inputs(d)
        for name in parser.parse_args().models:
            fit(name, d, w, x)
