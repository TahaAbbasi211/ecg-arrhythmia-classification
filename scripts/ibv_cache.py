"""Cache residual queries and a separate archive of confirmed development examples."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scripts.mcg_cache import dataset as previous, provenance as upstream
from scripts.mcg_report import fresh, selection
from scripts.msv_cache import file
from scripts.rsn_baseline import load
from scripts.rsn_metrics import reference
from scripts.lpr_audit import labels
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.mcg import policy
from src.ibv_features import extract
from src.research import REPORT, RUN

TARGETS = ("p04608", "p06042")
DATA = RUN / "ibv-development.npz"


def development():
    rows = read("mcg-results")["records"]
    return rows["development"] | rows["fresh"]


def stamp():
    paths = [
        Path("src/ibv_features.py"),
        Path("scripts/ibv_cache.py"),
        Path("src/mcg.py"),
        REPORT / "mcg-frozen.json",
        REPORT / "mcg-results.json",
    ]
    return ":".join([upstream(), *(digest(p) for p in paths)])


def residual(grid, d):
    updated = policy(grid, d, read("mcg-frozen"))[0]["adaptive"]
    keep = updated[1][grid[1] == 1] == 1
    return updated, {k: v[keep] for k, v in d.items()}


def build(item):
    k, query = item
    with np.load(file(k)) as f:
        a = dict(f)
    q = a["q"]
    t, y = reference(k)
    donors = []
    if k not in TARGETS and len(q):
        lo = labels(q, t, y, 36)
        hi = labels(q, t, y, 54)
        for c in (0, 1, 2):
            ix = np.flatnonzero(
                (lo == c)
                & (hi == c)
                & a["safe"]
                & (a["ratio"] < 0.44)
                & (a["pre"] > 0.29)
                & ~np.isin(q, query["peaks"])
            )
            for i in ix[np.linspace(0, len(ix) - 1, min(len(ix), 15), dtype=int)]:
                donors.append((q[i], c))
    peaks = np.r_[query["peaks"], np.array([p for p, c in donors], int)]
    order = np.argsort(peaks)
    d = extract(*load(k), a, peaks[order])
    out = {name: x[np.argsort(order)] for name, x in d.items()}
    for key in ("ref36", "ref54"):
        out[key] = np.r_[query[key], np.array([c for p, c in donors], int)]
    return dict(
        out,
        patient=np.repeat(k, len(peaks)),
        peaks=peaks,
        donor=np.arange(len(peaks)) >= len(query["peaks"]),
    )


def dataset():
    with np.load(DATA) as f:
        d = dict(f)
    if d.pop("stamp").item() != stamp():
        raise ValueError("Stale morphology cache")
    return d


def queries():
    d = previous()
    hashes = selection()["records"]
    for k, r in sorted(development().items(), key=lambda kv: kv[0] not in TARGETS):
        if not r["36"]["adaptive"]["calls"][0]:
            continue
        if k in hashes:
            _, row, _ = fresh(k, hashes[k])
        else:
            ix = d["patient"] == k
            row = {n: v[ix] for n, v in d.items()}
        _, row = residual((row["peaks"], np.ones(len(row["peaks"]), int)), row)
        yield k, {n: row[n] for n in ("peaks", "ref36", "ref54")}


if __name__ == "__main__":
    rows = []
    with ProcessPoolExecutor(3) as pool:
        for i, row in enumerate(pool.map(build, queries()), 1):
            rows.append(row)
            if i <= 2:
                np.savez(RUN / ("ibv-" + row["patient"][0] + ".npz"), **row)
            if i % 20 == 0 or i <= 2:
                print(i, flush=True)
    np.savez(DATA, **{n: np.concatenate([r[n] for r in rows]) for n in rows[0]}, stamp=stamp())
