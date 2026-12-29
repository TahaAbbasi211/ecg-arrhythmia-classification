"""Residual grid after both automatic Bayesian routes. Keep reference data separate."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
from scripts.hba_cache import cache as previous, group, historical
from scripts.hba_report import settings, cohorts
from scripts.pv_base import CACHE
from src.hba_policy import evaluate


@lru_cache(None)
def source():
    return settings()[0]


def development():
    return historical() + cohorts()["external"]


def cache(d, k):
    return CACHE / f"sme-{d}-{k}.npz"


def residual(row, person):
    policies, s = evaluate(row, person, source())
    prior = policies["full"]
    take = prior[row["idx"]] == 2
    return dict(
        prior=prior,
        idx=row["idx"][take],
        **{
            k: row[k][take] for k in ("x", "v", "p0", "encoder", "support", "adaptive", "spread", "rank")
        },
        **{k: s[k][take] for k in ("bayes", "sd", "flat", "mixed", "balanced", "local", "route")},
    )


def build(item):
    with np.load(previous(*item)) as f:
        row = dict(f)
    a = residual(row, group(item))
    np.savez_compressed(
        cache(*item), **a, **{k: row[k] for k in ("p", "base", "keep", "times", "labels", "y")}
    )
    return len(a["idx"])


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        print(sum(pool.map(build, development(), chunksize=12)))
