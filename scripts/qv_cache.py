"""Build morphology and timing evidence from two raw leads without reference features."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import numpy as np
import wfdb
from scripts.pv_cache import cache_file
from scripts.pv_base import CACHE, DEV, HOLD, CONTROLS, metadata, recording
from scripts.pv_followup import FOLLOW
from scripts.pv_fetch import FOLDER, MANIFEST as FIRST
from scripts.pv_replication import DIR, REPEAT, MANIFEST as SECOND
from scripts.qv_temporal import TEMPORAL, CONFIRM, FINAL, LATER, recording as later, sources
from scripts.train_v3 import fast_filtfilt_sos
from src.qrs_validation import features

PREVIOUS = (DEV, HOLD, FOLLOW, REPEAT, *CONTROLS)


def keys(db):
    if db in (TEMPORAL, CONFIRM, LATER.name):
        return list(sources())
    if db == REPEAT:
        return list(json.loads(SECOND.read_text()))
    return list(metadata(HOLD if db == FOLLOW else db))


def pair(db, key):
    if db == LATER.name:
        return later(key, LATER)
    if db == TEMPORAL:
        return later(key)
    if db == CONFIRM:
        return later(key, FINAL)
    if db in (FOLLOW, REPEAT):
        directory, manifest, start = (FOLDER, FIRST, 1800) if db == FOLLOW else (DIR, SECOND, 0)
        path = directory / key
        if (
            sha256(path.with_suffix(".dat").read_bytes()).hexdigest()
            != json.loads(manifest.read_text())[key]
        ):
            raise ValueError("Changed source")
        r = wfdb.rdrecord(str(path), sampfrom=start * 128, sampto=3600 * 128)
        return r.p_signal, r.fs
    return recording(db, key)[:2]


def target(db, key):
    return CACHE / f"qv-{db}-{key}.npz"


def prepare(item):
    db, key = item
    signal, fs = pair(db, key)
    with np.load(cache_file(db, key)) as row:
        p, x, base = row["p"], row["x"], row["base"]
        q = features(signal, fs, p, base, x, fast_filtfilt_sos)
        np.savez_compressed(target(db, key), q=q, peaks=p, base=base)
    print(db, key, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--temporal", action="store_true")
    group.add_argument("--confirmation", action="store_true")
    group.add_argument("--later", action="store_true")
    args = parser.parse_args()
    dbs = (
        (LATER.name,)
        if args.later
        else (CONFIRM,)
        if args.confirmation
        else (TEMPORAL,)
        if args.temporal
        else PREVIOUS
    )
    tasks = [(db, key) for db in dbs for key in keys(db)]
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(prepare, tasks))
