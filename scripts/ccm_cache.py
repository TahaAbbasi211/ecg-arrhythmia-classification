"""Rebuild fixed residual calls for development, without reading the third MGH sample."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
from scripts.sme_cache import group, development, cache as previous
from scripts.sme_external import eligible as secondary
from scripts.sme_report import settings
from scripts.pv_base import CACHE
from src.ccm_memory import residual
from src.research import RUN

LOCAL = RUN / "ccm-local.npz"


@lru_cache(None)
def source():
    return settings()[0]


def items():
    return development() + secondary()


def cache(d, k):
    return CACHE / f"ccm-{d}-{k}.npz"


def build(item):
    with np.load(previous(*item)) as f:
        row = dict(f)
    a = residual(row, group(item), source())
    np.savez_compressed(
        cache(*item), **a, **{k: row[k] for k in ("p", "base", "keep", "times", "labels", "y")}
    )
    idx = a.pop("idx")
    del a["prior"]
    if not len(idx):
        return None
    return dict(**a, y=row["y"][idx], u=np.repeat(group(item), len(idx)))


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        rows = [r for r in pool.map(build, items(), chunksize=8) if r is not None]
    a = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    print(len(a["y"]))
    np.savez(LOCAL, **a)
