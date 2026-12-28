"""Build morphology and timing evidence from two raw leads without reference features."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import wfdb
from scripts.pv_cache import cache_file
from scripts.pv_base import CACHE, DEV, HOLD, CONTROLS, metadata, recording
from scripts.pv_followup import FOLLOW
from scripts.pv_fetch import FOLDER, MANIFEST as FIRST
from scripts.pv_replication import DIR, REPEAT, MANIFEST as SECOND
from scripts.qv_temporal import (
    INITIAL,
    FINAL,
    LATER,
    CHECK,
    RHYTHM,
    REPLICATION,
    CLUSTERS,
    WINDOWS as TEMPORAL_WINDOWS,
    recording as later,
    sources,
)
from scripts.train_v3 import fast_filtfilt_sos
from src.qrs_validation import features
from src.datasets import spec

PREVIOUS = (DEV, HOLD, FOLLOW, REPEAT, *CONTROLS)
WINDOWS = {w.name: w for w in TEMPORAL_WINDOWS}


def keys(db):
    if db in ("edb", "incartdb"):
        return spec(db)["records"]
    if db in WINDOWS:
        return list(sources())
    if db == REPEAT:
        return list(json.loads(SECOND.read_text()))
    return list(metadata(HOLD if db == FOLLOW else db))


def pair(db, key):
    if db == "incartdb":
        return incart(key)
    if db == "edb":
        return european(key)
    if db in WINDOWS:
        return later(key, WINDOWS[db])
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


def incart(key, window=None):
    cfg = spec("incartdb")
    stop = 1800 * cfg["fs"]
    if window is not None and (window.start != 0 or window.end != stop):
        raise ValueError("Unexpected INCART window")
    r = wfdb.rdrecord(str(Path(cfg["path"]) / key), channels=[1, 6], sampto=stop)
    if r.fs != cfg["fs"] or r.sig_name != ["II", "V1"] or r.p_signal.shape != (stop, 2):
        raise ValueError("Expected complete INCART leads II and V1")
    return r.p_signal, r.fs


def european(key, window=None):
    cfg = spec("edb")
    stop = 1800 * cfg["fs"]
    if window is not None and (window.start != 0 or window.end != stop):
        raise ValueError("Unexpected European ST-T window")
    r = wfdb.rdrecord(str(Path(cfg["path"]) / key), sampto=stop)
    if r.fs != cfg["fs"] or r.p_signal.shape != (stop, 2):
        raise ValueError("Expected a complete half-hour on both channels")
    return r.p_signal, r.fs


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
    for flag, block in (
        ("--temporal", INITIAL),
        ("--confirmation", FINAL),
        ("--later", LATER),
        ("--check", CHECK),
        ("--rhythm", RHYTHM),
        ("--replication", REPLICATION),
        ("--clusters", CLUSTERS),
    ):
        group.add_argument(flag, dest="window", action="store_const", const=block)
    args = parser.parse_args()
    dbs = (args.window.name,) if args.window else PREVIOUS
    tasks = [(db, key) for db in dbs for key in keys(db)]
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(prepare, tasks))
