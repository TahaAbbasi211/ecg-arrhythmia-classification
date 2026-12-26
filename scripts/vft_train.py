"""Patient-held-out V/F training. The test folds never participate in normalization."""

import argparse
import time
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from scripts.ns_train import data
from scripts.fusion_train import partition
from src.vf_sequence import COLUMNS, predict, restore, train, waveform
from src.research import REPORT, RUN, save

CONFIG = {"cnn": (False, 42), "sequence": (True, 42), "replicate": (True, 73)}


def fit(name):
    d = data()
    with np.load(RUN / "p-development.npz") as f:
        b = f["b"]
    wave = np.empty((len(b), 2, 96), np.float32)
    for i in np.unique(d["rec"]):
        m = d["rec"] == i
        wave[m] = waveform(b[m])
    del b
    aux = np.ascontiguousarray(np.load(RUN / "fusion-x.npy", mmap_mode="r")[:, COLUMNS])
    y = d["y"]
    scores = np.full(len(y), np.nan)
    temporal, seed = CONFIG[name]
    rows = []
    for i in [0, 1, 2, 3, None]:
        start = time.perf_counter()
        test = partition(d, [i]) if i is not None else np.zeros(len(y), bool)
        state = train(wave, aux, d["rec"], y, d["id"], ~test, temporal, seed)
        net = restore(state)
        if i is None:
            torch.save(state, RUN / f"vft-{name}.pt")
        else:
            ids = np.flatnonzero(test)
            scores[ids] = predict(net, state, wave, aux, d["rec"], ids)
        rows.append(
            dict(
                fold=i,
                train=np.unique(d["id"][~test]),
                test=np.unique(d["id"][test]),
                counts=np.bincount(y[~test], minlength=6),
                loss=state["history"],
            )
        )
        print(name, i, round(time.perf_counter() - start, 1), state["history"][-1], flush=True)
    if not np.isfinite(scores).all():
        raise ValueError("Incomplete scores")
    np.save(RUN / f"vft-{name}.npy", scores)
    save(
        REPORT / f"vft-{name}.json",
        dict(
            torch=str(torch.__version__),
            seed=seed,
            temporal=temporal,
            parameters=sum(p.numel() for p in net.parameters()),
            folds=rows,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=CONFIG)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(1):
        fit(parser.parse_args().name)
