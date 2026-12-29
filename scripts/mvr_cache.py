"""Keep morphology extraction independent of all replay and challenge references."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
from threadpoolctl import threadpool_limits
from scripts.arr_cache import split
from scripts.arr_followup import groups
from scripts.dro_report import read
from scripts.mvr_data import historical, selection, gridfile, restore, download
from scripts.rsn_candidates import path
from scripts.rsn_baseline import load
from scripts.rsn_metrics import reference, align
from src.mvr import surrogate, prepare
from src.research import RUN


def cache(k):
    return RUN / f"mvr-{k}.npz"


def replay():
    return sum(groups().values(), [])


def challenge(consecutive=False):
    return [k for k, r in selection(consecutive)["yield"].items() if r["sparse"]]


@lru_cache(None)
def settings():
    return read("arr-frozen")


def build(item):
    k, role = item
    new = role in ("challenge", "consecutive")
    row = selection(role == "consecutive")["records"][k] if new else historical()[k]
    download((k, row))
    source = gridfile(k) if new or not path(k).exists() else path(k)
    if not source.exists() and role == "replay":
        restore(k)
    with threadpool_limits(1), np.load(source) as source_file:
        a = dict(source_file)
        signal, fs = load(k)
        if role in ("train", "calibration"):
            q, x = surrogate(signal, fs, a)
            labels = align(a["p"], *reference(k), 36)
            data = dict(x=x, y=labels[np.searchsorted(a["p"], q)])
        else:
            data = prepare(signal, fs, a, settings())
    np.savez(cache(k), role=role, **data)
    print(k, role, len(data["x"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["development", "replay", "challenge", "consecutive"])
    args = parser.parse_args()
    if args.stage == "development":
        roles = {role: split()[role] for role in ("train", "calibration")}
    elif args.stage == "replay":
        roles = dict(replay=replay())
    else:
        roles = {args.stage: challenge(args.stage == "consecutive")}
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(build, [(k, role) for role, keys in roles.items() for k in keys]))
