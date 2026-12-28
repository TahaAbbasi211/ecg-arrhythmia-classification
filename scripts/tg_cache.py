"""Build ECG graph inputs with no reference labels. Reuse the timing audit grid."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import tempfile
import numpy as np
import wfdb
from scripts.dro_report import read
from scripts.pt_cache import cache as previous
from scripts.pt_nsr import FOLDER
from scripts.pt_report import cohorts, subject
from scripts.pv_cache import cache_file
from scripts.pv_base import CACHE
from scripts.qv_cache import pair
from scripts.train_v3 import fast_filtfilt_sos
from src.datasets import spec
from src.pt_timing import revise
from src.beat_graph import eligible, graph


@lru_cache(None)
def split():
    links = read("svc-summary")["links"]
    a = cohorts(links)
    partitions = read("svc-frozen")["protocol"]["groups"]
    units = {
        name: {subject(d, k, links) for d, keys in ds.items() for k in keys}
        for name, ds in partitions.items()
    }
    parts = {name: [] for name in ("fit", "calibrate", "target", "test", "long", "nsr")}
    for d, k in a["all_windows"]:
        u = subject(d, k, links)
        if (d, k) == ("svdb", "852"):
            name = "target"
        elif (d, k) in a["external"]:
            name = "long"
        elif (d, k) in a["nsrdb"]:
            name = "nsr"
        elif u in units["fit"]:
            name = "fit"
        elif u in units["calibrate"]:
            name = "calibrate"
        else:
            name = "test"
        parts[name].append((d, k))
    return parts


def cache(d, k):
    return CACHE / f"tg-{d}-{k}.npz"


def signal(d, k, prefix):
    if not d.startswith(("ltafdb_", "ltdb_", "nsrdb_")):
        return pair(d, k)
    db, h = d.split("_")
    start = 0 if db == "nsrdb" else int(h) * 3600 * 128
    root = {"ltafdb": prefix, "ltdb": Path(spec("ltdb")["path"]), "nsrdb": FOLDER}[db]
    r = wfdb.rdrecord(
        str(root / k),
        sampfrom=start,
        sampto=start + 3600 * 128,
        channels=[0, 1],
        physical=db == "ltafdb",
    )
    return (r.p_signal if db == "ltafdb" else r.d_signal.astype(float) / 200), r.fs


def build(task):
    d, k, prefix = task
    with np.load(previous(d, k)) as a, np.load(cache_file(d, k)) as r:
        np.testing.assert_array_equal(a["p"], r["p"])
        p, keep, base = a["p"], a["keep"], r["base"]
        prior = revise(a["prior"], keep, a["idx"], a["x"])
    sig, fs = signal(d, k, prefix) if len(eligible(p, base, prior, keep)) else (None, None)
    ids, x, labels = graph(sig, fs, p, base, prior, keep, fast_filtfilt_sos)
    np.savez_compressed(cache(d, k), p=p, keep=keep, prior=prior, idx=ids, x=x, clusters=labels)
    print(d, k, len(ids), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parts", nargs="+", choices=list(split()))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, ProcessPoolExecutor(5) as pool:
        if "long" in args.parts:
            from scripts.vf_data import verified_prefixes

            verified_prefixes(spec("ltafdb"), Path(tmp))
        list(pool.map(build, [(d, k, Path(tmp)) for s in args.parts for d, k in split()[s]]))
