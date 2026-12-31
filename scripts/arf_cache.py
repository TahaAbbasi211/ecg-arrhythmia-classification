"""Reconstruct residual S populations from both LAV cohorts without changing their labels."""

import numpy as np
from pathlib import Path
from scripts.dro_report import read
from scripts.lav_cache import dataset as previous, collect, provenance as upstream
from scripts.verify_assets import digest
from src.lav_retrieval import retrieve
from src.lav import policy as earlier
from src.research import RUN, REPORT

DATA = RUN / "arf-development.npz"
TARGETS = ("p00433", "p00633", "p03534")


def development():
    rows = read("lav-results")["records"]
    return rows["development"] | rows["fresh"]


def provenance():
    files = [
        Path("scripts/arf_cache.py"),
        Path("src/lav.py"),
        Path("src/lav_retrieval.py"),
        *[REPORT / f"lav-{n}.json" for n in ("bank", "frozen", "results")],
    ]
    return ":".join([upstream(), *(digest(p) for p in files)])


def residual(grid, d):
    previous_grid = earlier(grid, d, read("lav-frozen"))[0]["adaptive"]
    keep = previous_grid[1][grid[1] == 1] == 1
    return previous_grid, {k: v[keep] for k, v in d.items()}


def build():
    bank = read("lav-bank")
    if set(bank["patient"]) & set(TARGETS):
        raise ValueError("Design cases in donor bank")
    a = previous()
    rows = read("lav-results")["records"]["fresh"]
    new = [collect(k) for k, r in rows.items() if r["candidates"]]
    d = {n: np.concatenate([a[n], *[r[n] for r in new]]) for n in a}
    d.update(retrieve(d, d["patient"], bank))
    _, d = residual((d["peaks"], np.ones(len(d["peaks"]), int)), d)
    for k, r in development().items():
        ix = d["patient"] == k
        for t in ("36", "54"):
            counts = np.bincount(d["ref" + t][ix], minlength=6)
            counts[4] = 0
            old = r[t]["adaptive"]
            np.testing.assert_equal(counts, np.array(old["cm"])[:, 1])
            np.testing.assert_equal(ix.sum(), old["calls"][0])
    np.savez(DATA, **d, stamp=provenance())


def dataset():
    with np.load(DATA) as f:
        d = dict(f)
    if d.pop("stamp").item() != provenance():
        raise ValueError("Stale development cache")
    return d


if __name__ == "__main__":
    build()
