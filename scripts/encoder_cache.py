"""Build SSL representations on the frozen domain graph peak grid."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import tempfile
import numpy as np
from scripts.dro_report import read
from scripts.dig_cache import cache as previous, MANIFESTS
from scripts.pv_base import CACHE
from scripts.tg_cache import split, signal
from scripts.tg_ltstdb import read_block
from scripts.train_v3 import fast_filtfilt_sos
from src.datasets import spec
from src.domain_graph import attach, scores
from src.domain_guard import guarded
from src.encoder_features import features


def cache(d, k):
    return CACHE / f"encoder-{d}-{k}.npz"


@lru_cache(None)
def settings():
    return read("dig-frozen"), read("encoder-ssl")


def build(task):
    d, k, prefix = task
    cfg, model = settings()
    with np.load(previous(d, k)) as a:
        p, b, keep, idx = [a[key] for key in ("p", "prior", "keep", "idx")]
        x = attach(a["x"], a["proto"])
    prior = guarded(b, keep, idx, x, scores(x, cfg["models"]["full"]), cfg["limit"])[0]
    valid = prior[idx] == 2
    idx, x = idx[valid], x[valid, 0, 0]
    sig, fs = None, None
    if len(idx):
        if d in MANIFESTS:
            sig, fs = read_block(k, json.loads(MANIFESTS[d].read_text())[k])[:2]
        else:
            sig, fs = signal(d, k, prefix)
    h = features(sig, fs, p, keep, prior, idx, x, model, fast_filtfilt_sos)
    np.savez_compressed(cache(d, k), p=p, prior=prior, keep=keep, idx=idx, x=h)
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
