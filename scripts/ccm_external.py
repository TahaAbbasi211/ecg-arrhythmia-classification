"""Prepare the third MGH/MF sample with the same two-lead waveform pipeline."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import time
import numpy as np
import wfdb
from scripts.ccm_mgh import manifest, ROOT, acquire
from scripts.hba_external import leads
from scripts.sme_external import waveform
from scripts.sme_cache import build as previous_layer, cache as prepared
from scripts.hba_cache import store, cache, group
from scripts.tcr_tail import grid
from scripts.s_data import references
from src.portable import sanitize_signal
from src.pipeline import AAMI_MAP
from src.research import save

SCREEN = Path("configs/ccm-channels.json")


def eligible():
    rows = json.loads(SCREEN.read_text())
    if set(rows) != set(manifest()):
        raise ValueError("Missing channel screening")
    return [("mghdb", k) for k, v in rows.items() if v]


def screen(key):
    acquire(key + ".hea", manifest()[key]["hashes"]["hea"])
    header = wfdb.rdheader(str(ROOT / key))
    if header.fs != 360:
        raise ValueError("Unexpected sample rate")
    try:
        return leads(header.sig_name)
    except ValueError:
        print(key, header.sig_name[:3], flush=True)
        return []


def build(item):
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(1)
    _, key = item
    for ext, sha in manifest()[key]["hashes"].items():
        acquire(key + "." + ext, sha)
    path = str(ROOT / key)
    channels = screen(key)
    raw = waveform(key, channels)
    signal = np.column_stack([sanitize_signal(channel, 360) for channel in raw.T])
    with threadpool_limits(1):
        a = grid(signal, 360, group(item))
    ann = wfdb.rdann(path, "ari")
    ids = np.array([i for i, s in enumerate(ann.symbol) if s in AAMI_MAP], int)
    times = ann.sample[ids].astype(int)
    labels = np.array(["NSVFQ".index(AAMI_MAP[ann.symbol[i]]) for i in ids], int)
    y, _ = references(a["p"], times, labels)
    a.update(y=y, times=times, labels=labels)
    store(item, a)
    previous_layer(item)
    print(key, channels, len(a["p"]), flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    jobs = list(manifest())
    rows = {}
    futures = []
    deadline = time.monotonic() + 1200
    with ProcessPoolExecutor(4) as pool:
        while jobs:
            for k in jobs.copy():
                if args.wait and not (ROOT / (k + ".dat")).exists():
                    continue
                channels = screen(k)
                rows[k] = channels
                item = ("mghdb", k)
                if channels and not (args.resume and cache(*item).exists() and prepared(*item).exists()):
                    futures.append(pool.submit(build, item))
                jobs.remove(k)
            if time.monotonic() > deadline:
                raise RuntimeError(jobs)
            if jobs:
                time.sleep(3)
        if SCREEN.exists() and json.loads(SCREEN.read_text()) != rows:
            raise ValueError("Changed channels")
        save(SCREEN, {k: rows[k] for k in manifest()})
        for f in futures:
            f.result()
