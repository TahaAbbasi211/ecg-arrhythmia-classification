"""Reconstruct the guarded baseline before fitting any new ventricular rules."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scripts.amv_data import development
from scripts.nqr_cache import row
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.nqr import policy
from src.nqr_guard import guarded
from src.research import REPORT, RUN

TARGETS = ("p01103", "p07389")


def stamp():
    paths = [
        Path(p)
        for p in (
            "scripts/amv_cache.py",
            "scripts/nqr_cache.py",
            "src/nqr.py",
            "src/nqr_features.py",
            "src/nqr_guard.py",
        )
    ]
    return ":".join(
        digest(p) for p in [*paths, REPORT / "nqr-frozen.json", REPORT / "nqr-guard-summary.json"]
    )


def build(k):
    d, (p, old, t, y) = row(k)
    grids, info = policy((p, old), d["peaks"], d["x"], d["ok"], read("nqr-frozen"))
    _, pred = guarded(grids, info)
    keep = pred[old == 1] == 1
    inputs = {n: a[keep] for n, a in d.items()}
    np.testing.assert_array_equal(p[pred == 1], inputs["peaks"])
    np.savez(
        RUN / f"amv-{k}.npz",
        **inputs,
        p=p,
        pred=pred,
        t=t,
        y=y,
        stamp=stamp(),
        prior=info["eligible"][keep],
    )
    return k


def load(k):
    with np.load(RUN / f"amv-{k}.npz") as f:
        d = dict(f)
    if d.pop("stamp").item() != stamp() or not (d["patient"] == k).all():
        raise ValueError("Invalid cached patient")
    return d


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        for i, k in enumerate(pool.map(build, sorted(development(), key=lambda k: k not in TARGETS)), 1):
            if i <= 2 or i % 20 == 0:
                print(i, k, flush=True)
