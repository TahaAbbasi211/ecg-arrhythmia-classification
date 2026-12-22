"""Patient-grouped development ablations and cross-fitted hybrid predictions."""

import argparse
import time
import numpy as np
from threadpoolctl import threadpool_limits
import torch

from src.p_hybrid import train, predict
from src.p_region import RR_WIDTH, P_NAMES, transform
from src.research import REPORT, RUN, save

WIDTH = {
    "hybrid": RR_WIDTH + len(P_NAMES),
    "cnn_rr": RR_WIDTH,
    "cnn": 0,
    "qrs_rr": RR_WIDTH,
    "ds1_only": RR_WIDTH + len(P_NAMES),
}
SEEDS = {"hybrid": [42, 73], "cnn_rr": [42], "cnn": [42], "qrs_rr": [42], "ds1_only": [42]}


def development():
    with np.load(RUN / "p-development.npz", allow_pickle=False) as archive:
        data = dict(archive)
    subjects = data["subjects"][data["rec"]]
    if set(data["fold"]) != set(range(4)) or len(set(subjects)) != 54:
        raise ValueError("Missing groups")
    if any(len(np.unique(data["fold"][subjects == k])) != 1 for k in set(subjects)):
        raise ValueError("Overlapping folds")
    return data


def prepare():
    d = development()
    f, wave = transform(d["x"], d["b"], d["rec"])
    np.savez(RUN / "p-context.npz", f=f, wave=wave)
    print("features", f.shape, wave.shape, flush=True)


def fit_folds(name):
    d = development()
    subjects = d["subjects"][d["rec"]]
    with np.load(RUN / "p-context.npz") as ctx:
        wave = ctx["wave"]
        f = ctx["f"][:, : WIDTH[name]]
    if name == "qrs_rr":
        # Same CNN and training budget with the three pre-QRS channels masked.
        wave[:, :3] = 0
    y = d["y"]
    scores = np.full((len(SEEDS[name]), len(y)), np.nan)
    history = []
    for i in range(4):
        test = d["fold"] == i
        tr = (~test) & (y < 2)
        if name == "ds1_only":
            tr &= np.char.startswith(subjects, "mitdb-")
        if set(subjects[tr]) & set(subjects[test]):
            raise ValueError("Patient leakage")
        for j, seed in enumerate(SEEDS[name]):
            start = time.perf_counter()
            state = train(wave[tr], f[tr], y[tr], subjects[tr], seed)
            scores[j, test] = predict(state, wave[test], f[test])
            history.append(
                dict(
                    fold=i,
                    seed=seed,
                    train=np.unique(subjects[tr]),
                    validation=np.unique(subjects[test]),
                    counts=np.bincount(y[tr]),
                    loss=state["history"],
                )
            )
            print(
                name,
                i,
                seed,
                "loss",
                round(state["history"][-1], 4),
                "s",
                round(time.perf_counter() - start, 1),
                flush=True,
            )
    if not np.isfinite(scores).all():
        raise ValueError("Incomplete OOF")
    np.save(RUN / f"p-{name}.npy", scores)
    save(REPORT / f"p-{name}.json", dict(torch=str(torch.__version__), epochs=8, history=history))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("actions", nargs="+", choices=["prepare", *WIDTH])
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(2):
        for action in parser.parse_args().actions:
            if action == "prepare":
                prepare()
            else:
                fit_folds(action)
