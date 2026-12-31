"""Cache morphology without annotations, then attach outcomes for development only."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scripts.dro_report import read
from scripts.msv_cache import file
from scripts.rsn_baseline import load
from scripts.vq_cache import features, stamp
from scripts.vq_development import sample
from scripts.verify_assets import digest
from src.lav_features import extract
from src.research import RUN, REPORT
from src.vq import policy

TARGETS = ("p06293", "p08616", "p09998")
DATA = RUN / "lav-development.npz"


def development():
    rows = read("vq-results")["records"]
    return rows["development"] | rows["fresh"] | read("vq-repeat")["records"]


def provenance():
    paths = [
        Path("src/lav_features.py"),
        Path("scripts/lav_cache.py"),
        Path("src/vq.py"),
        *[REPORT / f"vq-{k}.json" for k in ("results", "repeat", "frozen")],
    ]
    return ":".join([stamp(), *(digest(p) for p in paths)])


def extract_record(k):
    grid, d = features(k)
    grids, _ = policy(grid, d, read("vq-frozen"))
    p, pred = grids["adaptive"]
    keep = pred[grid[1] == 1] == 1
    with np.load(file(k)) as f:
        local = extract(*load(k), dict(f), p[pred == 1])
    return (p, pred), dict({key: v[keep] for key, v in d.items()}, **local), keep


def collect(k):
    grid, d, keep = extract_record(k)
    ref = sample(k)
    for name in ("peaks", "patient", "ref36", "ref54"):
        d[name] = ref[name][keep]
    np.testing.assert_equal(grid[0][grid[1] == 1], d["peaks"])
    return d


def dataset():
    with np.load(DATA) as f:
        d = dict(f)
    if d.pop("stamp").item() != provenance():
        raise ValueError("Rebuild development features")
    return d


if __name__ == "__main__":
    old = development()
    keys = [k for k, r in old.items() if r["36"]["adaptive"]["calls"][0]]
    rows = []
    with ProcessPoolExecutor(3) as cpu:
        for k, r in zip(keys, cpu.map(collect, keys), strict=True):
            for t in ("36", "54"):
                counts = np.bincount(r["ref" + t], minlength=6)
                counts[4] = 0
                np.testing.assert_equal(counts, np.asarray(old[k][t]["adaptive"]["cm"])[:, 1])
            rows.append(r)
            if len(rows) % 25 == 0 or len(rows) == len(keys):
                print(len(rows), k, flush=True)
    np.savez(DATA, **{n: np.concatenate([r[n] for r in rows]) for n in rows[0]}, stamp=provenance())
