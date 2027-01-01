"""Rebuild the frozen LQR comparator and attach both reference alignments."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import numpy as np
from scripts.lqr_cache import read, signal, meta, groups, independent, REPORT, digest, reference, ROOT
from scripts.lqr_replication import replication
from scripts.lqr_review import bundle, features, recover
from scripts.pnm_reserve import independent as held
from src.pnm_features import describe

CACHE = ROOT.parent / "biovanta-pnm"


def split():
    history = groups()
    later = replication()
    target = {"p03890": later.pop("p03890")}
    return dict(
        target=target,
        calibration=independent() | later | history["target"] | history["history"],
        training=history["training"],
    )


@lru_cache(None)
def stamp():
    paths = [
        Path("src/pnm_features.py"),
        Path("scripts/pnm_cache.py"),
        REPORT / "lqr-results.json",
        REPORT / "lqr-replication.json",
    ]
    return ":".join(digest(p) for p in paths)


def build(item):
    k, r = item
    row = read(k)
    a, b, t, y = [row[n] for n in ("p", "q", "t", "y")]
    modes, _ = bundle()
    peaks, x = features(row["peaks"], row["x"], row["d"], k)
    (p, q), _ = recover((a, b), peaks, x, modes)
    pos, desc = describe(*signal(k, r or meta()[2].get(k)), (p, q), a[b == 2])
    ix = np.searchsorted(p, pos)
    refs = {f"ref{tol}": reference(p, t, y, tol)[ix] for tol in (36, 54)}
    CACHE.mkdir(exist_ok=True)
    np.savez(CACHE / f"{k}.npz", p=p, q=q, t=t, y=y, peaks=pos, x=desc, stamp=stamp(), **refs)
    return k


def load(k):
    with np.load(CACHE / f"{k}.npz") as f:
        d = dict(f)
    if d.pop("stamp").item() != stamp():
        raise ValueError("Stale patient features")
    return d


def prepare(parts):
    with ProcessPoolExecutor(4) as pool:
        for group, records in parts.items():
            for i, k in enumerate(pool.map(build, records.items()), 1):
                if i % 50 == 0 or i == len(records):
                    print(group, i, k, flush=True)


if __name__ == "__main__":
    import sys

    prepare(dict(held=held()) if "--held" in sys.argv else split())
