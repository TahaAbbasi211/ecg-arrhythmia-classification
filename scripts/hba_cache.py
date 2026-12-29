"""Cache prior decisions and fixed predictors. All reference columns are kept separate."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
from scripts.tcr_report import settings
from scripts.tcr_train import encoder
from scripts.tcr_tail import tails, group as prior_group
from scripts.tcr_cache import items, cache as previous
from scripts.pv_base import CACHE
from src.tcr_guard import evaluate


def historical():
    return items() + tails()


def group(item):
    return "mghdb-" + item[1] if item[0] == "mghdb" else prior_group(item)


def cache(d, k):
    return CACHE / f"hba-{d}-{k}.npz"


@lru_cache(None)
def source():
    return settings()[0]


def residual(a, person):
    policies, s = evaluate(a, person, encoder(), source())
    keep = s["route"] == 0
    return dict(
        prior=policies["full"],
        idx=a["idx"][keep],
        x=a["x"][keep],
        v=a["votes"][keep],
        p0=a["prob"][keep],
        spread=a["spread"][keep],
        **{k: s[k][keep] for k in ("encoder", "support", "adaptive", "mixed", "rank")},
    )


def store(item, a):
    row = residual(a, group(item))
    np.savez_compressed(
        cache(*item), **row, **{k: a[k] for k in ("p", "base", "keep", "times", "labels", "y")}
    )
    return len(row["idx"])


def build(item):
    with np.load(previous(*item)) as file:
        a = dict(file)
    return store(item, a)


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        print(sum(pool.map(build, historical(), chunksize=6)))
