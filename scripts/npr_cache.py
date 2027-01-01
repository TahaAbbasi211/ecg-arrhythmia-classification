"""Extract NPR features after the frozen PNM decisions, prior to alignment."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import numpy as np
from scripts.pnm_cache import split, held, signal, meta, load, reference, REPORT, digest, CACHE as OLD
from scripts.pnm_review import verify
from scripts.pnm_confirm_data import confirmation
from scripts.npr_reserve import independent
from src.npr_features import extract

CACHE = OLD.parent / "biovanta-npr"


def groups():
    parts = split()
    parts["calibration"].update(held() | confirmation())
    if len(set().union(*parts.values())) != 990:
        raise ValueError("Invalid patient split")
    return parts


@lru_cache(None)
def stamp():
    paths = [
        Path("src/npr_features.py"),
        Path("scripts/npr_cache.py"),
        Path("scripts/pnm_review.py"),
        REPORT / "pnm-results.json",
        REPORT / "pnm-confirmation-results.json",
    ]
    return ":".join(digest(p) for p in paths)


def build(item):
    k, r = item
    row = load(k)
    p, previous, t, y, checked, base = [row[n] for n in ("p", "q", "t", "y", "peaks", "x")]
    (_, q), _ = verify((p, previous), checked, base)
    peaks, x, d, anchors = extract(*signal(k, r or meta()[2].get(k)), (p, q), checked, previous)
    idx = np.searchsorted(p, np.r_[peaks, anchors])
    refs = {f"ref{tol}": reference(p, t, y, tol)[idx] for tol in (36, 54)}
    CACHE.mkdir(exist_ok=True)
    np.savez(CACHE / f"{k}.npz", p=p, q=q, t=t, y=y, peaks=peaks, x=x, d=d, stamp=stamp(), **refs)
    return k


def read(k):
    with np.load(CACHE / f"{k}.npz") as f:
        d = dict(f)
    if d.pop("stamp").item() != stamp():
        raise ValueError("Stale NPR cache")
    return d


def prepare(parts):
    with ProcessPoolExecutor(4) as pool:
        for role, records in parts.items():
            for i, k in enumerate(pool.map(build, records.items()), 1):
                if i % 50 == 0 or i == len(records):
                    print(role, i, k, flush=True)


if __name__ == "__main__":
    import sys

    prepare(dict(held=independent()) if "--held" in sys.argv else groups())
