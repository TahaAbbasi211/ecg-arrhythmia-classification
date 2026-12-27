"""Rebuild local AF classification timelines and verify the full research comparator."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import wfdb
from scripts.dro_report import read
from scripts.vft_metrics import matrix
from scripts.vfs_metrics import reviewed
from scripts.rs_fetch import FILE_NEW, DIRECTORY
from scripts.s_data import references
from scripts.sp_fetch import FILE
from src.pipeline import AAMI_MAP
from src.research import RUN
from src.datasets import spec

DEV = "ltafdb"
HOLD = "af28"
CONTROLS = ("mitdb", "svdb")
CACHE = RUN / "peak-validation"


@lru_cache(None)
def metadata(db):
    return read("sp-ltafdb" if db == HOLD else "dc-" + db)["records"]


def recording(db, key):
    if db in (DEV, HOLD):
        path = DIRECTORY / key
        manifest = json.loads((FILE_NEW if db == DEV else FILE).read_text())[key]
        for ext in ("hea", "atr", "dat"):
            if (
                sha256(path.with_suffix("." + ext).read_bytes()).hexdigest()
                != manifest["prefix" if ext == "dat" else ext]
            ):
                raise ValueError("Changed AF signal or annotations")
        end = 1800 * 128
        r = wfdb.rdrecord(str(path), sampto=end)
        ann = wfdb.rdann(str(path), "atr", sampto=end - 1)
    else:
        cfg = spec(db)
        path = str(Path(cfg["path"]) / key)
        r = wfdb.rdrecord(path)
        ann = wfdb.rdann(path, "atr")
    lead = r.sig_name.index("MLII") if db == "mitdb" else 0
    use = [i for i, a in enumerate(ann.symbol) if a in AAMI_MAP]
    labels = np.array(["NSVFQ".index(AAMI_MAP[ann.symbol[i]]) for i in use], int)
    times = np.rint(ann.sample[use] * 360.0 / r.fs).astype(int)
    return r.p_signal[:, [lead, 1 - lead]], r.fs, times, labels


def file(db, key):
    return CACHE / f"{db}-{key}.npz"


def events(y, base, missed):
    referrals = np.bincount(y[(base == 6) & (y != 4)], minlength=6)
    return reviewed(matrix(y, np.where(base == 6, 3, base), missed), referrals)


def verify(db, key, p, base, times, labels):
    y, m = references(p, times, labels)
    cm = events(y, base, m)
    np.testing.assert_array_equal(cm, metadata(db)[key]["cm"], err_msg=db + "-" + key)
    return y, cm


def generate(keys):
    import torch
    from scripts.rs_full import segment
    from scripts.tcp_external import models

    torch.set_num_threads(1)
    with threadpool_limits(1):
        bundle = models()
        for key in keys:
            signal, fs, times, labels = recording(HOLD, key)
            result, p = segment(*signal.T, fs, bundle)
            verify(HOLD, key, p, result["base"], times, labels)
            np.savez(file(HOLD, key), peaks=p, base=result["base"])
            print(key, len(p), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    records = list(metadata(HOLD))
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(generate, [records[i :: args.workers] for i in range(args.workers)]))
