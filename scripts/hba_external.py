"""Run the fixed two-lead upstream pipeline on independent MGH/MF recordings."""

from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
import wfdb
from scripts.hba_mgh import FILE, ROOT, acquire
from scripts.hba_cache import store, cache, group
from scripts.s_data import references
from scripts.tcr_tail import grid
from src.pipeline import AAMI_MAP


def external():
    return [("mghdb", k) for k in json.loads(FILE.read_text())["records"]]


def leads(names):
    ecg = [i for i, n in enumerate(names) if "ECG" in n.upper()]
    if len(ecg) < 2:
        raise ValueError(f"Missing two ECG signals {names}")
    preferred = [i for i in ecg if names[i].split()[-1].upper() == "II"]
    first = (preferred or ecg)[0]
    return [first, next(i for i in ecg if i != first)]


def build(item):
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(1)
    _, key = item
    row = json.loads(FILE.read_text())["records"][key]
    for ext, sha in row["hashes"].items():
        acquire(key + "." + ext, sha)
    path = str(ROOT / key)
    header = wfdb.rdheader(path)
    channels = leads(header.sig_name)
    record = wfdb.rdrecord(path, channels=channels)
    if record.fs != 360 or not np.isfinite(record.p_signal).all():
        raise ValueError(f"Unexpected waveform {key}")
    with threadpool_limits(1):
        a = grid(record.p_signal, record.fs, group(item))
    ann = wfdb.rdann(path, "ari")
    ids = np.array([i for i, s in enumerate(ann.symbol) if s in AAMI_MAP], int)
    times = ann.sample[ids].astype(int)
    labels = np.array(["NSVFQ".index(AAMI_MAP[ann.symbol[i]]) for i in ids], int)
    y, _ = references(a["p"], times, labels)
    a.update(y=y, times=times, labels=labels)
    store(item, a)
    print(key, channels, len(a["p"]), flush=True)


def attempt(item):
    try:
        build(item)
    except Exception as exc:
        print(item[1], type(exc).__name__, str(exc)[:280], flush=True)
        return False
    return True


if __name__ == "__main__":
    import argparse
    import time

    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--wait", action="store_true", help="Process verified records while download runs"
    )
    args = parser.parse_args()
    jobs = [item for item in external() if not args.resume or not cache(*item).exists()]
    with ProcessPoolExecutor(4) as pool:
        if args.wait:
            futures = []
            deadline = time.monotonic() + 1200
            while jobs and time.monotonic() < deadline:
                for item in jobs.copy():
                    if (ROOT / (item[1] + ".dat")).exists():
                        futures.append(pool.submit(attempt, item))
                        jobs.remove(item)
                if jobs:
                    time.sleep(3)
            ok = [f.result() for f in futures] + [False for _ in jobs]
        else:
            ok = list(pool.map(attempt, jobs))
    if not all(ok):
        raise RuntimeError("Incomplete external cache")
