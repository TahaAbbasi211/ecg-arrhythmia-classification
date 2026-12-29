"""Residual grid after the guarded class-conditional policy."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
from scripts.ccm_cache import group, cache as previous, items as development
from scripts.ccm_external import eligible as third
from scripts.ccm_repeat import eligible as fourth
from scripts.ccm_followup import settings
from scripts.pv_base import CACHE
from src.ccm_guard import evaluate
from src.research import RUN

LOCAL = RUN / "lsb-local.npz"


@lru_cache(None)
def source():
    return settings()[0]


def items():
    return development() + third() + fourth()


def cache(d, k):
    return CACHE / f"lsb-{d}-{k}.npz"


def residual(row, person):
    policies, s = evaluate(row, person, source())
    prior = policies["full"]
    take = prior[row["idx"]] == 2
    return dict(
        prior=prior,
        idx=row["idx"][take],
        prob=s["probabilities"][take],
        conflict=s["route"][take] == 2,
        **{
            k: row[k][take]
            for k in ("x", "v", "bank", "mixture", "support", "encoder", "flat", "bayes", "sd")
        },
    )


def build(item):
    with np.load(previous(*item)) as f:
        row = dict(f)
    a = residual(row, group(item))
    np.savez_compressed(
        cache(*item), **a, **{k: row[k] for k in ("p", "base", "keep", "times", "labels", "y")}
    )
    idx = a.pop("idx")
    del a["prior"]
    if len(idx):
        return dict(
            **a,
            y=row["y"][idx],
            u=np.repeat(group(item), len(idx)),
            window=np.repeat("/".join(item), len(idx)),
        )


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        rows = [r for r in pool.map(build, items(), chunksize=8) if r is not None]
    np.savez(LOCAL, **{k: np.concatenate([r[k] for r in rows]) for k in rows[0]})
