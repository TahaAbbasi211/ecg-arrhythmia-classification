"""Extract residual ECG waveforms without reading beat outcomes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import tempfile
import numpy as np
from scripts.encoder_cache import cache as previous
from scripts.dig_cache import MANIFESTS
from scripts.pv_base import CACHE
from scripts.tg_cache import split, signal
from scripts.tg_ltstdb import read_block
from scripts.train_v3 import fast_filtfilt_sos
from src.datasets import spec
from src.mst_features import windows


def cache(d, k):
    return CACHE / f"mst-{d}-{k}.npz"


def build(task):
    d, k, prefix = task
    with np.load(previous(d, k)) as a:
        p, idx = a["p"], a["idx"]
    sig, fs = None, None
    if len(idx):
        if d in MANIFESTS:
            sig, fs = read_block(k, json.loads(MANIFESTS[d].read_text())[k])[:2]
        else:
            sig, fs = signal(d, k, prefix)
    w = windows(sig, fs, p, idx, fast_filtfilt_sos)
    np.savez_compressed(cache(d, k), centers=p[idx], w=w)
    print(d, k, len(idx), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", nargs="+", choices=[*split(), *MANIFESTS])
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, ProcessPoolExecutor(4) as pool:
        if "long" in args.groups:
            from scripts.vf_data import verified_prefixes

            verified_prefixes(spec("ltafdb"), Path(tmp))
        tasks = []
        for g in args.groups:
            items = (
                split()[g] if g in split() else [(g, k) for k in json.loads(MANIFESTS[g].read_text())]
            )
            tasks.extend((d, k, Path(tmp)) for d, k in items)
        list(pool.map(build, tasks, chunksize=4))
