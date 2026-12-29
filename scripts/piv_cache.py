"""Cache the previous automatic decisions and remaining candidate vectors."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
from scipy.special import expit
from scripts.cpr_cache import cohorts
from scripts.dro_report import read
from scripts.mar_freeze import inputs, settings, unit
from scripts.mar_report import later_tasks
from scripts.piv_extra import records, cache as extra
from scripts.pv_base import CACHE
from src.mar import design, parent, retrieve
from src.mar_guard import guarded


def tasks():
    return sum(cohorts().values(), []) + later_tasks()


def fresh():
    return [("fresh-" + d, k) for d, k in records()]


def person(item, links):
    d, k = item
    return unit(d.removeprefix("fresh-"), k, links)


def cache(d, k):
    return CACHE / f"piv-grid-{d}-{k}.npz"


@lru_cache(None)
def model():
    return read("mar-frozen")["models"]["full"]


def residual(keep, before, idx, x, p, old, retr, h, m):
    cfg = model()
    q = expit(design(p, retr, m, "full") @ cfg["weights"])
    prior, route = guarded(before, keep, idx, x, h, m, p, q, cfg["limit"])
    use = route == 0
    return dict(keep=keep, prior=prior, idx=idx[use], x=x[use], prob=q[use], m=m[use], h=h[use])


def prepare(a, name, cfg):
    keep = a["keep"]
    args = parent(a["prior"], keep, a["idx"], a["x"], a["prob"], name, cfg)
    return residual(keep, *args, retrieve(args[2], name, cfg["bank"]))


def build(item):
    d, k = item
    if d.startswith("fresh-"):
        cfg, links = settings()
        with np.load(extra(d[6:], k)) as a:
            features = prepare(a, person(item, links), cfg)
            row = {v: a[v] for v in ("p", "base", "times", "labels", "y")}
    else:
        _, row, *args = inputs(d, k)
        features = residual(*args)
    np.savez_compressed(cache(d, k), **row, **features)
    return len(features["idx"])


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        for batch in (tasks(), fresh()):
            print(len(batch), sum(pool.map(build, batch, chunksize=8)), flush=True)
