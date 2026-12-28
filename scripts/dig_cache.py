"""Build post-attention candidate graphs plus patient prototypes without reference features."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import tempfile
import numpy as np
from scripts.dro_report import read
from scripts.gat_train import inputs
from scripts.pv_base import CACHE
from scripts.pv_cache import cache_file
from scripts.tg_cache import split, signal
from scripts.tg_ltstdb import FILE, DB, read_block
from scripts.gat_replication import FILE as SECOND, DB as FOLLOW
from scripts.dig_replication import FILE as THIRD, DB as REPEAT
from scripts.train_v3 import fast_filtfilt_sos
from src.datasets import spec
from src.gat_gate import ensembles
from src.gat_guard import guarded
from src.domain_graph import prototypes

MANIFESTS = {DB: FILE, FOLLOW: SECOND, REPEAT: THIRD}


def parts():
    return dict(
        split(), **{d: [(d, k) for k in json.loads(file.read_text())] for d, file in MANIFESTS.items()}
    )


def cache(d, k):
    return CACHE / f"dig-{d}-{k}.npz"


@lru_cache(None)
def parent():
    return read("gat-frozen")


def build(task):
    d, k, prefix = task
    cfg = parent()
    b, keep, idx, x, _ = inputs(d, k)
    prior = guarded(b, keep, idx, x, ensembles(x, cfg["models"]), cfg["limit"])[0]
    valid = prior[idx] == 2
    idx, x = idx[valid], x[valid]
    with np.load(cache_file(d, k)) as f:
        p = f["p"]
    sig, fs = None, None
    if len(idx):
        if d in MANIFESTS:
            sig, fs = read_block(k, json.loads(MANIFESTS[d].read_text())[k])[:2]
        else:
            sig, fs = signal(d, k, prefix)
    proto = prototypes(sig, fs, p, prior, keep, idx, fast_filtfilt_sos)
    np.savez_compressed(cache(d, k), p=p, prior=prior, keep=keep, idx=idx, x=x, proto=proto)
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
