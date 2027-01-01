"""Reconstruct the native guarded baseline for reserved patients."""

from concurrent.futures import ProcessPoolExecutor
from scripts.amv_freeze import sources, split
from scripts.amv_cache import build
from scripts.cpt_cache import build as restore
from scripts.dro_report import read


def prepare(item):
    k, _ = item
    restore(item)
    return build(k)


if __name__ == "__main__":
    if read("amv-frozen")["sources"] != sources():
        raise ValueError("Frozen experiment changed")
    _, held = split()
    with ProcessPoolExecutor(4) as pool:
        for i, k in enumerate(pool.map(prepare, held.items()), 1):
            print(i, k, flush=True)
