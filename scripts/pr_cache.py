"""Cache pre-QRS recurrence without passing any annotation into feature extraction."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
from scripts.br_cache import prepare as parent
from scripts.br_freeze import data
from scripts.dro_report import read
from scripts.pv_base import CACHE
from scripts.qv_cache import keys, pair
from scripts.qv_temporal import RHYTHM
from scripts.train_v3 import fast_filtfilt_sos
from src.beat_protection import protected
from src.p_rhythm import features


def path(db, key):
    return CACHE / f"pr-{db}-{key}.npz"


@lru_cache(None)
def limits():
    return read("br-frozen")["limits"]


def prepare(item):
    db, key = item
    if db == RHYTHM.name:
        parent(item)
    z, keep, r = data(db, key)
    base, p, x = r["base"], r["p"], r["x"]
    prior = protected(base, keep, x, z, limits())
    signal, fs = pair(db, key)
    f = features(signal, fs, p, x, base, keep, z, prior, fast_filtfilt_sos)
    take = np.flatnonzero(f[:, :, 0].max(1) > 0)
    np.savez_compressed(path(db, key), p=p, prior=prior, idx=take, f=f[take], z=z[take])
    print(db, key, len(take), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", nargs="+", choices=[*read("br-summary")["cohorts"], RHYTHM.name])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    dbs = args.db or list(read("br-summary")["cohorts"])
    jobs = [(d, k) for d in dbs for k in keys(d)]
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(prepare, jobs))
