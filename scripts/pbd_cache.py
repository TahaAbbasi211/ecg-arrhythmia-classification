"""Reuse the frozen temporal decisions and separately refit without LTSTDB s3077."""

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import lru_cache
import json
import numpy as np
from scripts.cpr_cache import links
from scripts.dro_report import read
from scripts.pbd_extra import FILE, cache as extra
from scripts.piv_cache import cache as previous, person, tasks, fresh
from scripts.piv_train import infer, domain, protocol
from scripts.piv_sensitivity import EXCLUDE
from scripts.pv_base import CACHE
from src.piv_guard import guarded, protected


@lru_cache(None)
def identity():
    return links(), json.loads(FILE.read_text())


def group(item):
    mapping, intervals = identity()
    return intervals[item[1]]["person"] if item[0] == "reserved" else person(item, mapping)


def held_hours():
    return [("reserved", key) for key in identity()[1]]


def cache(d, k, refit=False):
    return CACHE / f"pbd-{'refit' if refit else 'main'}-{d}-{k}.npz"


@lru_cache(None)
def settings(refit=False):
    cfg = read("piv-frozen")
    if cfg["protocol"] != protocol():
        raise ValueError("Changed temporal protocol")
    limits = read("piv-guard")
    if refit:
        archive = read("piv-sensitivity")
        for key, fold in archive["folds"].items():
            if any(EXCLUDE in ids for ids in fold["plan"].values()):
                raise ValueError("Contaminated sensitivity fold")
            cfg["protocol"]["plans"][key] = deepcopy(fold["plan"])
            cfg["heads"]["full"]["domains"][key] = dict(weights=fold["weights"], **fold["locked"])
            limits[key] = fold["revised"]
    return cfg, limits


def residual(a, name, refit=False):
    cfg, limits = settings(refit)
    key = domain(name, cfg)
    if refit and key is None:
        raise ValueError("Missing exclusion fold")
    q, r, limit, h, v = infer(a, name, cfg)
    _, route = guarded(a, q, r, limits.get(key, {}).get("limit", 1.0), h, v)
    prior, route = protected(a, q, route, limit)
    take = route == 0
    return dict(
        prior=prior,
        idx=a["idx"][take],
        x=a["x"][take],
        m=a["m"][take],
        old=a["prob"][take],
        prob=q[take],
        vote=v[take],
        margin=h[take],
    )


def build(item):
    name = group(item)
    with np.load((extra if item[0] == "reserved" else previous)(*item)) as f:
        a = dict(f)
    row = {k: a[k] for k in ("p", "base", "keep", "times", "labels", "y")}
    for refit in (True, False) if name.startswith("ltstdb-") and name != EXCLUDE else (False,):
        values = residual(a, name, refit)
        np.savez_compressed(cache(*item, refit), **row, **values)
    return len(values["idx"])


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        for batch in (tasks() + fresh(), held_hours()):
            print(len(batch), sum(pool.map(build, batch, chunksize=8)), flush=True)
