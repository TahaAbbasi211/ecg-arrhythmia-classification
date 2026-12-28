"""Cache S/V cluster features on parent timelines without consulting reference labels."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import argparse
import numpy as np
from scripts.br_freeze import data
from scripts.dro_report import read
from scripts.pr_cache import path as previous, limits
from scripts.pv_base import CACHE
from scripts.qv_cache import pair
from scripts.train_v3 import fast_filtfilt_sos
from src.beat_protection import protected
from src.p_rhythm import revise
from src.sv_clusters import features


def path(db, key):
    return CACHE / f"svc-{db}-{key}.npz"


@lru_cache(None)
def settings():
    return read("pr-frozen")["limits"]


def timeline(db, key):
    z, keep, r = data(db, key)
    with np.load(previous(db, key)) as a:
        prior = protected(r["base"], keep, r["x"], z, limits())
        np.testing.assert_array_equal(prior, a["prior"])
        np.testing.assert_array_equal(r["p"], a["p"])
        idx = a["idx"]
        current = revise(prior, keep, idx, a["f"], z[idx], settings())
    return r, keep, current


def prepare(item):
    db, key = item
    row, keep, prior = timeline(db, key)
    p = row["p"]
    sig, fs = pair(db, key)
    ix, x = features(sig, fs, p, row["x"], row["base"], prior, keep, fast_filtfilt_sos)
    np.savez_compressed(path(db, key), p=p, prior=prior, idx=ix, x=x)
    print(db, key, len(ix), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    archive = read("pr-records")
    dbs = ["svdb", "mitdb", *[d for d in archive if d not in ("svdb", "mitdb")]]
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(prepare, [(d, key) for d in dbs for key in archive[d]]))
