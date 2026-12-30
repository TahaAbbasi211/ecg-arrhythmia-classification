"""Cache local evidence without reference labels."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from threadpoolctl import threadpool_limits
from scripts.dro_report import read
from scripts.lpr_data import selection
from scripts.mvr_data import load
from scripts.msv_cache import file
from scripts.psr_cache import cache as previous
from src.lpr import extract
from src.research import RUN


def cache(k):
    return RUN / f"lpr-{k}.npz"


def development():
    return {k: r for g in read("psr-results")["records"].values() for k, r in g.items()} | read(
        "psr-challenge"
    )["records"]


def held():
    return [k for k, r in selection()["yield"].items() if r["sparse"]]


def build(k):
    with threadpool_limits(1), np.load(previous(k)) as a, np.load(file(k)) as b:
        np.savez(cache(k), **extract(*load(k), dict(a), dict(b)))
    return k


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--held", action="store_true")
    with ProcessPoolExecutor(3) as pool:
        for i, k in enumerate(pool.map(build, held() if parser.parse_args().held else development()), 1):
            print(i, k, flush=True)
