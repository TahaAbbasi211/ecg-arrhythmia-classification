"""Generate two-lead features separately from the reference-matching step."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scripts.pv_base import CACHE, CONTROLS, DEV, HOLD, file, metadata, recording, verify
from scripts.train_v3 import fast_filtfilt_sos
from src.peak_validation import extract
from src.research import RUN
from src.datasets import acquire


def cache_file(db, key):
    return CACHE / f"features-{db}-{key}.npz"


def prepare(item):
    db, key = item
    signal, fs, times, labels = recording(db, key)
    p, x = extract(signal, fs, fast_filtfilt_sos)
    path = file(db, key) if db == HOLD else RUN / "mt" / db / (key + ".npz")
    with np.load(path) as old:
        base = old["base"]
        if db == HOLD:
            np.testing.assert_array_equal(p, old["peaks"])
        y, cm = verify(db, key, p, base, times, labels)
        if db != HOLD:
            np.testing.assert_array_equal(y, old["y"])
    np.savez(cache_file(db, key), p=p, x=x, base=base, y=y, cm=cm, times=times, labels=labels)
    print(db, key, len(p), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    for db in CONTROLS:
        acquire(db, offline=True)
    jobs = [(db, key) for db in (DEV, HOLD, *CONTROLS) for key in metadata(db)]
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(prepare, jobs))
