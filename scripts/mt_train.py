"""Fit patient-grouped multi-scale models using all detected training beats."""

import argparse
from hashlib import sha256
import numpy as np
from threadpoolctl import threadpool_limits
import torch
from scripts.dro_report import read
from src.mt_policy import MODES
from src.temporal_fusion import Transformer, balanced_focal, features, context, predict
from src.research import REPORT, RUN, save


def prepare():
    with np.load(RUN / "p-development.npz") as f:
        x, b, y, rec, fold, subjects, keys = [
            f[k] for k in ("x", "b", "y", "rec", "fold", "subjects", "records")
        ]
    patients = subjects[rec]
    folds = read("tcp-frozen")["folds"]
    if set(patients) != set(folds) or any(np.any(fold[patients == k] != v) for k, v in folds.items()):
        raise ValueError("Patient folds changed")
    if np.any(np.diff(rec) < 0):
        raise ValueError("Interleaved records")
    vals = np.vstack([features(b[rec == i], x[rec == i]) for i in range(len(keys))])
    np.savez(RUN / "mt-development.npz", values=vals, y=y, segment=rec, fold=fold, patients=patients)
    print(len(keys), len(y), np.bincount(y), flush=True)


def fit(cache, y, patients, train, mode, seed, steps=300):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Transformer(mode)
    pool, windows = cache
    mu = pool[train].mean(0)
    sd = pool[train].std(0).clamp_min(0.02)
    target = torch.from_numpy(y)
    counts = torch.bincount(target[train], minlength=5)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.015)
    groups = []
    for label in range(5):
        ids = train[y[train] == label]
        _, inv, count = np.unique(patients[ids], return_inverse=True, return_counts=True)
        weights = 1 / count[inv]
        groups.append((ids, weights / weights.sum()))
    # Pre-sample once to avoid scanning large normal-beat pools every update.
    draws = np.column_stack(
        [
            rng.choice(ids, (steps, n), p=w)
            for (ids, w), n in zip(groups, (36, 10, 26, 16, 8), strict=True)
        ]
    )
    for step, ids in enumerate(draws):
        if step == int(0.8 * steps):
            opt.param_groups[0]["lr"] = 0.0005
        a = ((pool[windows[ids]] - mu) / sd).clamp(-5, 5)
        logits = net(a)
        loss = (
            torch.nn.functional.cross_entropy(logits, target[ids])
            if mode == "ce"
            else balanced_focal(logits, target[ids], counts)
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
    return net, mu, sd


def train(mode, data, cache):
    y, g, f = [data[k] for k in ("y", "patients", "fold")]
    y = np.where(y == 5, 4, y).astype(np.int64)
    seed = 73 if mode == "replicate" else 42
    oof = np.empty(len(y))
    logs = []
    for part in (0, 1, 2, 3, None):
        test = f == part
        keep = (data["y"] != 4) & ~test
        if mode == "exclude208":
            keep &= g != "mitdb-208"
        ids = np.flatnonzero(keep)
        if set(g[ids]) & set(g[test]):
            raise ValueError("Patient overlap")
        net, mu, sd = fit(cache, y, g, ids, mode, seed)
        logs.append(
            dict(
                fold=part,
                train=np.unique(g[ids]),
                test=np.unique(g[test]),
                counts=np.bincount(y[ids], minlength=5),
            )
        )
        if part is not None:
            oof[test] = predict(net, cache, np.flatnonzero(test), mu, sd)
        print(mode, part, len(ids), flush=True)
    file = REPORT / f"mt-{mode}.npz"
    np.savez_compressed(
        file, mean=mu.numpy(), scale=sd.numpy(), **{k: v.numpy() for k, v in net.state_dict().items()}
    )
    np.save(RUN / f"mt-{mode}.npy", oof)
    save(
        RUN / f"mt-{mode}.json",
        dict(seed=seed, folds=logs, sha256=sha256(file.read_bytes()).hexdigest()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modes", nargs="*", choices=(*MODES, "prepare"))
    torch.set_num_threads(1)
    with threadpool_limits(1):
        modes = parser.parse_args().modes
        if "prepare" in modes:
            prepare()
        data = dict(np.load(RUN / "mt-development.npz"))
        cache = context(data["values"], data["segment"])
        for mode in modes:
            if mode != "prepare":
                train(mode, data, cache)
