"""Preserve all primary and extended RBF decisions before testing alignment."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
from scripts.rbf_report import settings, previous_settings, population, cache as previous
from scripts.rbf_external import group as original
from scripts.rbf_single import items as single
from scripts.pv_base import CACHE
from src.rbf import residual as earlier
from src.rbf_followup import followup
from src.research import RUN

LOCAL = RUN / "cpa-local.npz"


def historical():
    return population() + single()


def group(item):
    return "-".join(item) if item[0] == "icentia" else original(item)


def cache(d, k):
    return CACHE / f"cpa-{d}-{k}.npz"


@lru_cache(None)
def source():
    return settings()[0]


def residual(row, person):
    a = earlier(row, previous_settings()[0])
    _, prior, s = followup(a, person, source())
    take = prior[a["idx"]] == 2
    return dict(
        prior=prior,
        idx=a["idx"][take],
        keep=row["keep"],
        score=s["probabilities"][take],
        **{
            k: a[k][take]
            for k in ("previous", "prob", "shifted", "support", "mixture", "bank", "x", "v")
        },
    )


def store(row, item):
    a = residual(row, group(item))
    np.savez_compressed(cache(*item), **a, **{k: row[k] for k in ("p", "base", "times", "labels", "y")})
    idx = a["idx"]
    if len(idx):
        return dict(
            **{k: v for k, v in a.items() if k not in ("prior", "idx", "keep")},
            u=np.repeat(group(item), len(idx)),
            window=np.repeat("/".join(item), len(idx)),
            y=row["y"][idx],
            peaks=row["p"][idx],
        )


def build(item):
    with np.load(previous(*item)) as f:
        return store(dict(f), item)


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        rows = [r for r in pool.map(build, historical(), chunksize=12) if r is not None]
    np.savez(LOCAL, **{k: np.concatenate([r[k] for r in rows]) for k in rows[0]})
