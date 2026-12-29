"""Freeze the previous multi-view decisions and extract reference-free context."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
from scripts.mve_cache import group, items, cache as previous
from scripts.mve_report import settings
from scripts.pv_base import CACHE
from src.tcr_context import residual


def cache(d, k):
    return CACHE / f"tcr-{d}-{k}.npz"


@lru_cache(None)
def model():
    return settings()[0]


def build(item):
    with np.load(previous(*item)) as file:
        a = dict(file)
    row = residual(a, group(item), model())
    np.savez_compressed(
        cache(*item), **row, **{k: a[k] for k in ("p", "base", "keep", "y", "times", "labels")}
    )
    return len(row["idx"])


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        for i in range(0, len(items()), 200):
            print(i, sum(pool.map(build, items()[i : i + 200], chunksize=6)), flush=True)
