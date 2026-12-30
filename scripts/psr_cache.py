"""Cache label-free P-wave and RR evidence for each rescue timeline."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from threadpoolctl import threadpool_limits
from scripts.dro_report import read
from scripts.msv_cache import file
from scripts.mvr_data import load
from scripts.psr_data import selection
from src.psr import extract
from src.research import RUN


def development():
    return {k: r for g in read("msv-followup")["records"].values() for k, r in g.items()} | read(
        "msv-joint"
    )["records"]


def held():
    return [k for k, r in selection()["yield"].items() if r["sparse"]]


def cache(k):
    return RUN / f"psr-{k}.npz"


def build(k):
    with threadpool_limits(1), np.load(file(k)) as data:
        np.savez(cache(k), **extract(*load(k), dict(data)))
    return k


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--held", action="store_true")
    with ProcessPoolExecutor(3) as pool:
        for i, k in enumerate(pool.map(build, held() if parser.parse_args().held else development()), 1):
            print(i, k, flush=True)
