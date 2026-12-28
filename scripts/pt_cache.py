"""Reproduce the previous S/V decisions and cache label-free timing evidence."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
from scripts.dro_report import read
from scripts.pv_base import CACHE
from scripts.svc_cache import timeline, path
from scripts.qv_cache import pair
from scripts.train_v3 import fast_filtfilt_sos
from src.pt_timing import candidates, features
from src.sv_safety import guarded


@lru_cache(None)
def settings():
    return read("svc-frozen")


def groups():
    g = settings()["protocol"]["groups"]
    develop = [(d, k) for a in ("fit", "calibrate") for d, keys in g[a].items() for k in keys]
    develop.append(("svdb", "852"))
    others = [(d, k) for d, rows in read("svc-records").items() for k in rows if (d, k) not in develop]
    return dict(develop=develop, replay=others)


def cache(d, k):
    return CACHE / f"pt-{d}-{k}.npz"


def prepare(item):
    d, k = item
    row, keep, prior = timeline(d, k)
    p, base = row["p"], row["base"]
    with np.load(path(d, k)) as a:
        np.testing.assert_array_equal(a["p"], p)
        np.testing.assert_array_equal(a["prior"], prior)
        b, _ = guarded(prior, keep, a["idx"], a["x"], settings()["contrast"])
    signal, fs = pair(d, k) if candidates(p, base, b, keep) is not None else (None, None)
    ids, x = features(signal, fs, p, base, b, keep, fast_filtfilt_sos)
    _, raw = features(signal, fs, p, base, b, keep, fast_filtfilt_sos, subtract=False)
    np.savez_compressed(cache(d, k), p=p, prior=b, keep=keep, idx=ids, x=x, raw=raw)
    if len(ids):
        print(d, k, len(ids), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["develop", "replay"])
    args = parser.parse_args()
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(prepare, groups()[args.group]))
