"""Recreate aligned two-lead views for the full historical research archive."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import tempfile
import numpy as np
import wfdb
from scripts.dig_cache import MANIFESTS
from scripts.dro_report import read
from scripts.mst_additional import FILE as EXTRA
from scripts.mar_more import FILE as LATER
from scripts.piv_extra import FILE as FRESH
from scripts.pbd_extra import FILE as HOURS
from scripts.pbd_cache import cache as previous, group, tasks, fresh, held_hours
from scripts.pv_base import CACHE
from scripts.tg_cache import signal
from scripts.tg_ltstdb import read_block
from scripts.train_v3 import fast_filtfilt_sos
from scripts.vf_data import verified_prefixes
from src.datasets import spec
from src.mve_views import prepare

FOLLOW = {"extra": EXTRA, "later": LATER, "fresh": FRESH}


def items():
    return tasks() + fresh() + held_hours()


def cache(d, k):
    return CACHE / f"mve-{d}-{k}.npz"


@lru_cache(None)
def model():
    return read("pbd-frozen")["models"]["full"]


def load(d, k, prefix):
    if d in MANIFESTS:
        return read_block(k, json.loads(MANIFESTS[d].read_text())[k])[:2]
    if d == "reserved":
        row = json.loads(HOURS.read_text())[k]
        db, k = row["db"], row["key"]
    elif "-" in d:
        period, db = d.split("-", 1)
        row = json.loads(FOLLOW[period].read_text())[db + "-" + k]
    else:
        return signal(d, k, prefix)
    path = Path(spec(db)["path"]) / k
    r = wfdb.rdrecord(
        str(path),
        sampfrom=row["start"],
        sampto=row["start"] + row["size"],
        channels=[0, 1],
        physical=db != "ltdb",
    )
    return (r.d_signal.astype(float) / 200 if db == "ltdb" else r.p_signal), r.fs


def build(job):
    item, prefix, resume = job
    path = cache(*item)
    if resume and path.exists():
        return 0
    try:
        with np.load(previous(*item)) as f:
            a = dict(f)
        row = prepare(a, group(item), model(), lambda: load(*item, prefix), fast_filtfilt_sos)
        np.savez_compressed(
            path, **row, **{k: a[k] for k in ("p", "base", "keep", "times", "labels", "y")}
        )
        return len(row["idx"])
    except Exception as exc:
        raise RuntimeError(f"Failed window {item}") from exc


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, ProcessPoolExecutor(4) as pool:
        verified_prefixes(spec("ltafdb"), Path(tmp))
        for start in range(0, len(items()), 100):
            batch = items()[start : start + 100]
            print(
                start,
                sum(pool.map(build, [(v, Path(tmp), args.resume) for v in batch], chunksize=2)),
                flush=True,
            )
