"""Reconstruct SPV and cache only the residual candidate features for development."""

import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scripts.spv_cache import load as prior, read, digest, build as restore, waveform
from scripts.spv_reserve import FIRST, FILE as LAST
from src.spv import policy, MODES
from src.ncv_features import track
from src.research import REPORT, RUN

TARGETS = ("p09497", "p03151", "p02993")


def development():
    keys = set()
    for name in ("spv", "spv-confirmation"):
        with (REPORT / f"{name}-patients.csv").open() as stream:
            keys.update(r["patient"] for r in csv.DictReader(stream))
    return sorted(keys, key=lambda k: (k not in TARGETS, k))


def signal(k, record=None):
    if record is None:
        for path in (FIRST, LAST):
            record = json.loads(path.read_text())["records"].get(k)
            if record is not None:
                break
    if record is not None:
        return waveform(record)
    with np.load(RUN / f"cpt-{k}.npz") as f:
        return f["x"], float(f["fs"])


def stamp():
    paths = [
        Path("src/ncv_features.py"),
        Path("scripts/ncv_cache.py"),
        Path("src/spv.py"),
        REPORT / "spv-frozen.json",
        REPORT / "spv-results.json",
        REPORT / "spv-confirmation.json",
    ]
    return ":".join(digest(path) for path in paths)


def comparator(k):
    d = prior(k)
    p, pred = d["p"], d["pred"]
    views = {n: (d[n], d[n + "_ok"]) for n in MODES}
    (_, out), details = policy((p, pred), d["peaks"], views, read("spv-frozen"))
    keep = ~details["active"]
    np.testing.assert_equal(d["peaks"][keep], p[out == 1])
    return d, out, keep


def build(item):
    k, r = item
    if r is not None:
        restore(item)
    d, pred, keep = comparator(k)
    x, ok = d["adaptive"][keep], d["adaptive_ok"][keep]
    if len(x):
        features, valid = track(*signal(k, r), d["p"], pred, x, ok)
    else:
        features, valid = track(np.empty(0), 250, d["p"], pred, x, ok)
    row = {n: d[n][keep] for n in ("patient", "peaks", "ref36", "ref54")}
    np.savez(RUN / f"ncv-{k}.npz", **row, x=features, ok=valid, stamp=stamp())
    return k


def load(k):
    with np.load(RUN / f"ncv-{k}.npz") as f:
        d = dict(f)
    if d.pop("stamp").item() != stamp() or not (d["patient"] == k).all():
        raise ValueError("Stale NCV cache")
    return d


def prepare(records):
    with ProcessPoolExecutor(4) as pool:
        for i, k in enumerate(pool.map(build, records.items()), 1):
            if k in TARGETS or i % 50 == 0 or i == len(records):
                print(i, k, flush=True)


def dataset(keys):
    rows = [load(k) for k in keys]
    return {n: np.concatenate([r[n] for r in rows]) for n in rows[0]}


if __name__ == "__main__":
    keys = development()
    prepare(dict.fromkeys(keys))
    np.savez(RUN / "ncv-development.npz", **dataset(keys))
