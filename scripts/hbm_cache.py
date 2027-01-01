"""Reconstruct the PIC comparator and compute label-free patient-specific prototypes."""

import csv
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scripts.pic_cache import residual, read
from scripts.cpt_cache import load
from scripts.cmr_cache import build
from src.pic import policy
from src.hbm_features import match
from src.research import REPORT, RUN

TARGETS = ("p02307", "p10356", "p00264")


def previous():
    ids = set()
    for name in ("pic-patients", "pic-replication-patients"):
        with (REPORT / (name + ".csv")).open() as stream:
            ids.update(row["patient"] for row in csv.DictReader(stream))
    return sorted(ids)


def setup():
    global base, extra, pic
    base, extra, pic = map(read, ("cmr-frozen", "cmr-extension", "pic-frozen"))


def extract(item):
    k, held = item
    if held:
        build(k)
    d, (p, pred, t, y) = residual(k, base, extra)
    (_, out), i = policy((p, pred), d["peaks"], d["x"], d["ok"], d["patient"], pic)
    row = {n: a[~i["active"]] for n, a in d.items()}
    np.testing.assert_equal(row["peaks"], p[out == 1])
    raw = load(k)
    np.testing.assert_equal(raw["p"], p)
    for name, count in (("multi", 12), ("single", 1)):
        row[name], row[name + "_ok"] = match(raw["x"], float(raw["fs"]), p, out, count)
    np.savez(RUN / f"hbm-{k}.npz", **row, p=p, pred=out, t=t, y=y)
    return k


def prepare(keys, held=False):
    with ProcessPoolExecutor(4, initializer=setup) as pool:
        for i, k in enumerate(pool.map(extract, [(k, held) for k in keys]), 1):
            if i % 20 == 0 or k in TARGETS or i == len(keys):
                print(i, k, flush=True)


def dataset(keys):
    rows = []
    for k in keys:
        with np.load(RUN / f"hbm-{k}.npz") as f:
            rows.append({n: f[n] for n in f.files if n not in ("p", "pred", "t", "y")})
    return {n: np.concatenate([r[n] for r in rows]) for n in rows[0]}


if __name__ == "__main__":
    keys = sorted(previous(), key=lambda k: k not in TARGETS)
    prepare(keys)
    np.savez(RUN / "hbm-development.npz", **dataset(keys))
