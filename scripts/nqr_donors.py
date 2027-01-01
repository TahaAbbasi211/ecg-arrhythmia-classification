"""Reuse confirmed donor beats from the sparse archive for cross-patient transfer."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scripts.ibv_cache import dataset, stamp as previous
from scripts.msv_cache import file
from scripts.rsn_baseline import load
from scripts.verify_assets import digest
from src.nqr_features import extract, NAMES
from src.research import RUN

DATA = RUN / "nqr-donors.npz"


def stamp():
    return ":".join(
        [previous(), digest(Path("src/nqr_features.py")), digest(Path("scripts/nqr_donors.py"))]
    )


def build(item):
    k, peaks, y = item
    order = np.argsort(peaks)
    with np.load(file(k)) as f:
        x, ok = extract(*load(k), f["q"], f["call"], peaks[order])
    return dict(x=x[ok, : len(NAMES)], y=y[order][ok], patient=np.repeat(k, ok.sum()))


def donors():
    with np.load(DATA) as f:
        row = dict(f)
    if row.pop("stamp").item() != stamp():
        raise ValueError("Stale donor cache")
    return row


if __name__ == "__main__":
    d = dataset()
    jobs = []
    for k in np.unique(d["patient"][d["donor"]]):
        ix = d["donor"] & (d["patient"] == k) & (d["ref36"] == d["ref54"])
        jobs.append((k, d["peaks"][ix], d["ref36"][ix]))
    rows = []
    with ProcessPoolExecutor(2) as pool:
        for i, row in enumerate(pool.map(build, jobs), 1):
            rows.append(row)
            if i % 50 == 0:
                print(i, flush=True)
    np.savez(DATA, **{n: np.concatenate([r[n] for r in rows]) for n in rows[0]}, stamp=stamp())
