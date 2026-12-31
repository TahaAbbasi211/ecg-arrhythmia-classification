"""Preserve the previous decision timeline while assembling the development cohort."""

from pathlib import Path
import numpy as np
from scripts.arf_cache import dataset as previous, provenance as upstream, residual as first
from scripts.lav_cache import collect
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.arf import policy as prior
from src.lav_retrieval import retrieve
from src.research import REPORT, RUN

TARGET = "p09482"
DATA = RUN / "mcg-development.npz"


def development():
    rows = read("arf-results")["records"]
    return rows["development"] | rows["fresh"]


def provenance():
    paths = [
        Path("scripts/mcg_cache.py"),
        Path("src/arf.py"),
        REPORT / "arf-frozen.json",
        REPORT / "arf-results.json",
    ]
    return ":".join([upstream(), *(digest(p) for p in paths)])


def residual(grid, d):
    current = prior(grid, d, read("arf-frozen"))[0]["adaptive"]
    keep = current[1][grid[1] == 1] == 1
    return current, {k: v[keep] for k, v in d.items()}


def build():
    earlier = previous()
    rows = []
    bank = read("lav-bank")
    if TARGET in bank["patient"]:
        raise ValueError("Design case in retrieval bank")
    for k, r in development().items():
        if not r["36"]["adaptive"]["calls"][0]:
            continue
        ix = earlier["patient"] == k
        if ix.any():
            d = {key: v[ix] for key, v in earlier.items()}
        else:
            d = collect(k)
            d.update(retrieve(d, k, bank))
            _, d = first((d["peaks"], np.ones(len(d["peaks"]), int)), d)
        _, d = residual((d["peaks"], np.ones(len(d["peaks"]), int)), d)
        for t in ("36", "54"):
            counts = np.bincount(d["ref" + t], minlength=6)
            counts[4] = 0
            old = r[t]["adaptive"]
            np.testing.assert_equal(counts, np.array(old["cm"])[:, 1])
            np.testing.assert_equal(len(d["peaks"]), old["calls"][0])
        rows.append(d)
    np.savez(DATA, **{n: np.concatenate([r[n] for r in rows]) for n in rows[0]}, stamp=provenance())


def dataset():
    with np.load(DATA) as f:
        d = dict(f)
    if d.pop("stamp").item() != provenance():
        raise ValueError("Stale development cache")
    return d


if __name__ == "__main__":
    build()
