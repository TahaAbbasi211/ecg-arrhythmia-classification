"""Derive label-free multiscale evidence from previously frozen timelines."""

from concurrent.futures import ProcessPoolExecutor
import argparse
import numpy as np
from threadpoolctl import threadpool_limits
from scripts.dro_report import read
from scripts.mvr_cache import cache
from scripts.mvr_data import gridfile, load
from scripts.rsn_candidates import path
from scripts.msv_data import selection
from scripts.pim_model import settings
from src.msv import evidence
from src.research import RUN


def file(k):
    return RUN / f"msv-{k}.npz"


def development():
    return [k for group in read("pim-followup")["records"].values() for k in group]


def held():
    return [k for k, r in selection()["yield"].items() if r["sparse"]]


def build(k):
    source = gridfile(k) if gridfile(k).exists() else path(k)
    with threadpool_limits(1), np.load(source) as raw, np.load(cache(k)) as a:
        data = evidence(*load(k), dict(raw), dict(a), settings())
        np.savez(file(k), **data)
    return k


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--held", action="store_true")
    keys = held() if parser.parse_args().held else development()
    with ProcessPoolExecutor(3) as pool:
        for i, k in enumerate(pool.map(build, keys), 1):
            print(i, k, flush=True)
