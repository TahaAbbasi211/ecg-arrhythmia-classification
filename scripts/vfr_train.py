"""Patient-grouped, multi-rate development and held-out source checks."""

import argparse
import time
import numpy as np
import torch
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from scripts.ns_train import data
from src.research import REPORT, RUN, save
from src.vf_multirate import RATES, WIDTH, predict, recording, restore, train

CONFIG = dict(full={}, replicate=dict(seed=73), single=dict(multirate=False), plain=dict(dg=False))


def prepare(d):
    vf = np.load(RUN / "vf-oof.npy")
    use = np.isin(d["y"], [2, 3]) | np.isin(vf.argmax(1), [2, 3])
    with np.load(RUN / "p-development.npz") as f:
        beats = f["b"]
    rr = np.load(RUN / "fusion-x.npy", mmap_mode="r")[:, :14]
    w = np.empty((use.sum(), len(RATES), 4, 96), np.float32)
    x = np.empty((use.sum(), len(RATES), WIDTH), np.float32)
    for k in np.unique(d["rec"]):
        rows = d["rec"] == k
        idx = rows[use]
        if not idx.any():
            continue
        b, r = beats[rows], rr[rows]
        for j, rate in enumerate(RATES):
            a, c = recording(b, r, rate)
            w[idx, j], x[idx, j] = a[use[rows]], c[use[rows]]
    return use, w, x


def fit(name, d, use, w, x):
    y = d["y"][use]
    patient = d["id"][use]
    fold = d["fold"][use]
    domain = np.char.startswith(patient, "incartdb-").astype(int)
    scores = np.full((use.sum(), len(RATES)), np.nan)
    results = []
    for i in [0, 1, 2, 3, "mitdb", "incartdb", None]:
        start = time.perf_counter()
        if isinstance(i, str):
            test = domain == int(i == "incartdb")
        elif i is None:
            test = np.zeros(len(y), bool)
        else:
            test = fold == i
        tr = ~test & np.isin(y, [2, 3])
        if set(patient[tr]) & set(patient[test]):
            raise ValueError("Patient overlap")
        state = train(w[tr], x[tr], y[tr], patient[tr], domain[tr], **CONFIG[name])
        net = restore(state)
        row = dict(
            fold=i,
            train=np.unique(patient[tr]),
            test=np.unique(patient[test]),
            counts=np.bincount(y[tr], minlength=4),
            history=state["history"],
        )
        if i is None:
            path = RUN / f"vfr-{name}.pt"
            torch.save(state, path)
            saved = torch.load(path, map_location="cpu", weights_only=True)
            np.testing.assert_array_equal(
                predict(net, state, w[:, 0], x[:, 0]), predict(restore(saved), saved, w[:, 0], x[:, 0])
            )
        else:
            p = np.column_stack([predict(net, state, w[test, j], x[test, j]) for j in range(len(RATES))])
            valid = np.isin(y[test], [2, 3])
            row["AP"] = [average_precision_score(y[test][valid] == 3, col[valid]) for col in p.T]
            row["shift"] = float(abs(p[valid, 0] - p[valid, -1]).mean())
            if not isinstance(i, str):
                scores[test] = p
        results.append(row)
        print(name, i, round(time.perf_counter() - start, 1), row.get("AP"), flush=True)
    if not np.isfinite(scores).all():
        raise ValueError("Missing validation scores")
    np.savez(RUN / f"vfr-{name}.npz", use=use, scores=scores)
    save(
        REPORT / f"vfr-{name}.json",
        dict(
            torch=str(torch.__version__),
            rates=RATES,
            parameters=sum(p.numel() for p in net.parameters()),
            options={k: state[k] for k in ("seed", "dg", "multirate")},
            folds=results,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", choices=CONFIG)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(1):
        d = data()
        use, w, x = prepare(d)
        print("Prepared", len(w), flush=True)
        for name in parser.parse_args().models:
            fit(name, d, use, w, x)
