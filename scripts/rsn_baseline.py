"""Rebuild the previous single-lead audit without reading any reference labels."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import wfdb
from scripts.cpa_data import ROOT, relative, manifest as first
from scripts.cpa_repeat import manifest as second
from scripts.cpa_cache import residual, cache
from scripts.rbf_external import grid, prepare, sanitize_signal
from scripts.cpa_quality import centers
from scripts.dro_report import read
from scripts.rsn_data import manifest, download
from scripts.rsn_stress import manifest as stress, download as extra
from scripts.cpa_train import protocol
from src.cpa_followup import evaluate
from src.research import RUN


@lru_cache(None)
def settings():
    cfg = read("cpa-frozen")
    if cfg["protocol"] != protocol():
        raise ValueError("Changed comparator")
    return cfg


def decisions(row, person):
    return evaluate(row, person, settings())[0]["full"]


def classify(signal, fs, person):
    # Tied channels are a compatibility input, never a second observation.
    if not len(centers(signal, fs)):
        return np.empty(0, int), np.empty(0, int)
    a = grid(np.repeat(signal[:, None], 2, axis=1), fs, person)
    features = prepare(a, person)
    features["keep"] = a["keep"]
    row = residual(features, person)
    return a["p"][a["keep"]], decisions(row, person)[a["keep"]]


def load(key):
    data = wfdb.rdrecord(str(ROOT / relative(key)))
    if data.n_sig != 1 or data.fs != 250:
        raise ValueError("Unexpected input")
    return sanitize_signal(data.p_signal[:, 0], data.fs), data.fs


def baseline_path(key):
    return RUN / f"rsn-original-{key}.npz"


def baseline(key):
    if key in first() or key in second():
        with np.load(cache("icentia", key)) as f:
            a = {name: f[name] for name in f.files if name not in ("times", "labels", "y")}
        return a["p"][a["keep"]], decisions(a, "icentia-" + key)[a["keep"]]
    with np.load(baseline_path(key)) as f:
        return f["p"], f["pred"]


def build(key):
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(1)
    if baseline_path(key).exists():
        return
    (download if key in manifest() else extra)(key)
    with threadpool_limits(1):
        p, pred = classify(*load(key), "icentia-" + key)
    np.savez(baseline_path(key), p=p, pred=pred)
    print(key, len(p), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stress", action="store_true")
    args = parser.parse_args()
    RUN.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(build, stress() if args.stress else manifest()))
