"""Construct disjoint surrogate development, replay and fresh single-lead feature sets."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from threadpoolctl import threadpool_limits
from scripts.arr_data import previous, manifest, download
from scripts.rsn_baseline import load, classify
from scripts.rsn_candidates import candidates, path
from scripts.rsn_metrics import reference, align
from scripts.dro_report import read
from src.arr import features
from src.research import RUN


def split():
    rows = read("rsn-records")
    old = sorted(k for k, r in rows.items() if "selective" in r["36"])
    ordinary = sorted(set(previous()) - set(old))
    return dict(train=ordinary[::3] + ordinary[1::3], calibration=ordinary[2::3], replay=old)


def fresh():
    return [k for k, r in manifest()["yield"].items() if r["sparse"]]


def cache(k):
    return RUN / f"arr-{k}.npz"


def build(item):
    k, role = item
    with threadpool_limits(1):
        if role == "fresh":
            import torch

            torch.set_num_threads(1)
            download((k, manifest()["records"][k]))
            signal, fs = load(k)
            p, pred = classify(signal, fs, "icentia-" + k)
            a = dict(p=p, pred=pred, **candidates(signal, fs, "icentia-" + k, p))
        else:
            download((k, previous()[k]))
            signal, fs = load(k)
            with np.load(path(k)) as f:
                a = dict(f)
        simulate = role in ("train", "calibration")
        p, labels, idx, x = features(signal, fs, a, simulate)
        data = dict(p=p, labels=labels, idx=idx, x=x, role=role)
        if simulate:
            data.update(y=align(p, *reference(k), 36)[idx])
        np.savez(cache(k), **data)
        print(k, role, len(idx), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    groups = dict(fresh=fresh()) if args.fresh else split()
    RUN.mkdir(exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(build, [(k, role) for role, keys in groups.items() for k in keys]))
