"""Prepare all remaining single-channel ST Change records as tied-input controls."""

from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
import wfdb
from scripts.tcp_fetch import FILE
from scripts.mlf_data import ROOT, fetch
from scripts.rbf_external import prepare, cache, grid, references, AAMI_MAP
from scripts.lsb_stdb import items as dual


def items():
    return [("stdb", k) for k in json.loads(FILE.read_text())["stdb"] if ("stdb", k) not in dual()]


def build(item):
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(1)
    d, k = item
    for ext, h in json.loads(FILE.read_text())[d][k].items():
        fetch(d, k + "." + ext, h)
    path = str(ROOT / d / k)
    raw = wfdb.rdrecord(path)
    if raw.fs != 360 or raw.n_sig != 1:
        raise ValueError("Unexpected lead count")
    person = "-".join(item)
    with threadpool_limits(1):
        a = grid(np.repeat(raw.p_signal, 2, axis=1), 360, person)
        out = prepare(a, person)
    ann = wfdb.rdann(path, "atr")
    ids = np.array([i for i, s in enumerate(ann.symbol) if s in AAMI_MAP], int)
    times = ann.sample[ids].astype(int)
    labels = np.array(["NSVFQ".index(AAMI_MAP[ann.symbol[i]]) for i in ids], int)
    y, _ = references(a["p"], times, labels)
    np.savez_compressed(
        cache(*item), **out, y=y, times=times, labels=labels, **{k: a[k] for k in ("p", "base", "keep")}
    )
    print(item, len(a["p"]), flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(build, items()))
