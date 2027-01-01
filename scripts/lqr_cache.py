"""Recreate AVD timelines and label candidate windows after extraction."""

from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from scripts.avd_cache import (
    CACHE,
    load,
    targets,
    development,
    held,
    signal,
    NCV,
    REPORT,
    digest,
    reference,
)
from scripts.avd_confirm_data import confirmation
from scripts.avd_review import models, verify
from scripts.avd_calibrate import scores
from scripts.lqr_reserve import held as independent
from src.lqr_features import extract

ROOT = CACHE.parent / "biovanta-lqr"


def groups():
    history = held() | confirmation()
    history.pop("p04558")
    return dict(target=targets(), history=history, training=development())


@lru_cache(None)
def meta():
    return (models(), digest(REPORT / "avd-trees.json"), json.loads(NCV.read_text())["records"])


@lru_cache(None)
def stamp():
    files = [
        Path("src/lqr_features.py"),
        Path("scripts/lqr_cache.py"),
        Path("scripts/avd_review.py"),
        REPORT / "avd-results.json",
        REPORT / "avd-confirmation-results.json",
    ]
    return ":".join(digest(f) for f in files)


def build(item):
    role, k, r = item
    data = load(k)
    cfg, h, old = meta()
    z = scores(k, h) if role in ("target", "training") else None
    p, q, t, y, peaks, types, x = [data[n] for n in ("p", "q", "t", "y", "peaks", "types", "x")]
    grid, info = verify((p, q), peaks, types, x, cfg, z)
    a, b = grid
    pos, f, d = extract(*signal(k, r or old.get(k)), grid, peaks, x, info)
    timeline = np.sort(np.r_[a, pos[f[:, 0] == 5]])
    ix = np.searchsorted(timeline, pos)
    np.testing.assert_equal(timeline[ix], pos)
    refs = {f"ref{tol}": reference(timeline, t, y, tol)[ix] for tol in (36, 54)}
    ROOT.mkdir(exist_ok=True)
    np.savez(ROOT / f"{k}.npz", p=a, q=b, t=t, y=y, peaks=pos, x=f, d=d, stamp=stamp(), **refs)
    return k


def read(k):
    with np.load(ROOT / f"{k}.npz") as f:
        d = dict(f)
    if d.pop("stamp").item() != stamp():
        raise ValueError("Stale feature cache")
    return d


def prepare(records):
    with ProcessPoolExecutor(4) as pool:
        for role, rows in records.items():
            for i, k in enumerate(pool.map(build, [(role, k, r) for k, r in rows.items()]), 1):
                if i % 50 == 0 or i == len(rows):
                    print(role, i, k, flush=True)


if __name__ == "__main__":
    import sys

    prepare(dict(independent=independent()) if "--held" in sys.argv else groups())
