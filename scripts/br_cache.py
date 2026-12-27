"""Prepare annotation-free evidence for a new reclassification stage."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scripts.dro_report import read
from scripts.pv_base import CACHE, DEV, HOLD, CONTROLS
from scripts.pv_followup import FOLLOW
from scripts.pv_replication import REPEAT
from scripts.qv_cache import keys, pair
from scripts.qv_freeze import load
from scripts.qv_temporal import TEMPORAL, CONFIRM, LATER
from scripts.train_v3 import fast_filtfilt_sos
from src.beat_reclassification import features
from src.qrs_protection import revised
from src.qrs_validation import evidence


def groups():
    first, second = keys(HOLD), keys(REPEAT)
    if set(first) & set(second) or set(first + second) != set(keys(CONFIRM)):
        raise ValueError("Invalid AF partition")
    return dict(
        calibration={
            DEV: keys(DEV),
            HOLD: first,
            FOLLOW: first,
            TEMPORAL: first,
            **{d: keys(d) for d in CONTROLS},
        },
        separate={REPEAT: second, TEMPORAL: second, CONFIRM: second},
        temporal={CONFIRM: first},
        future={LATER.name: keys(LATER.name)},
    )


def path(db, key):
    return CACHE / f"br-{db}-{key}.npz"


def prepare(item):
    db, key = item
    row = load(db, key)
    p, base, x, q = [row[k] for k in ("p", "base", "x", "q")]
    e = evidence(p, base, x, q, read("pv-risk")["model"])
    keep = ~(e["baseline"] | revised(e, q, read("qv-frozen")["best"]["rule"]))
    signal, fs = pair(db, key)
    z = features(signal, fs, p, base, x, keep, fast_filtfilt_sos)
    np.savez_compressed(path(db, key), p=p, base=base, keep=keep, z=z)
    print(db, key, (z[:, 0] > 0).sum(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("splits", nargs="+", choices=list(groups()))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    jobs = [(d, k) for split in args.splits for d, ids in groups()[split].items() for k in ids]
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(prepare, jobs))
