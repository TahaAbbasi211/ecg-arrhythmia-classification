"""Cache development candidates after the pre-existing strict transfer decision."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scripts.cpt_cache import load, development as early, stamp as previous
from scripts.cpt_inputs import inputs
from scripts.cpt_native import FILE as FIRST
from scripts.cpt_replication import FILE as LATER
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.cpt import policy
from src.nqr_features import extract
from src.research import REPORT, RUN

TARGETS = ("p08868", "p08600", "p00267")
DATA = RUN / "nqr-inputs.npz"


def development():
    return early() | json.loads(FIRST.read_text())["records"] | json.loads(LATER.read_text())["records"]


def stamp():
    paths = [
        Path("src/nqr_features.py"),
        Path("scripts/nqr_cache.py"),
        Path("src/cpt.py"),
        REPORT / "cpt-frozen.json",
        REPORT / "cpt-strict.json",
    ]
    return ":".join([previous(), *(digest(f) for f in paths)])


def row(k):
    d = load(k)
    a = inputs(d)
    p, pred = d["p"], d["pred"]
    grid = policy((p, pred), a["peaks"], a["features"], a["ok"], read("cpt-frozen"))[0]["strict"]
    keep = grid[1][pred == 1] == 1
    peaks = p[grid[1] == 1]
    x, ok = extract(d["x"], float(d["fs"]), p, d["calls"], peaks)
    features = dict(
        patient=np.repeat(k, len(peaks)),
        peaks=peaks,
        ref36=a["ref36"][keep],
        ref54=a["ref54"][keep],
        x=x,
        ok=ok,
    )
    return features, (*grid, d["t"], d["y"])


def build(k):
    return row(k)[0]


def dataset():
    with np.load(DATA) as f:
        d = dict(f)
    if d.pop("stamp").item() != stamp():
        raise ValueError("Stale inputs")
    return d


if __name__ == "__main__":
    rows = []
    keys = sorted(development(), key=lambda k: k not in TARGETS)
    with ProcessPoolExecutor(2) as pool:
        for i, r in enumerate(pool.map(build, keys), 1):
            if i <= 3:
                np.savez(RUN / ("nqr-" + keys[i - 1] + ".npz"), **r)
            rows.append(r)
            if i <= 3 or i % 20 == 0:
                print(i, flush=True)
    np.savez(DATA, **{n: np.concatenate([r[n] for r in rows]) for n in rows[0]}, stamp=stamp())
