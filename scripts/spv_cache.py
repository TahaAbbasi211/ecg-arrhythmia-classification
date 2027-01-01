"""Reconstruct residual S grids and recompute the HBM reference confusion matrices."""

import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scripts.hbm_train import read, digest
from scripts.ibv_followup import waveform
from scripts.rsn_metrics import reference, measure
from scripts.lpr_audit import labels
from src.hbm import policy
from src.spv_features import extract
from src.research import REPORT, RUN

TARGETS = ("p00980", "p02249", "p09782")


def development():
    with (REPORT / "hbm-patients.csv").open() as stream:
        return sorted(
            {r["patient"] for r in csv.DictReader(stream)}, key=lambda k: (k not in TARGETS, k)
        )


def stamp():
    files = [
        Path("src/spv_features.py"),
        Path("scripts/spv_cache.py"),
        REPORT / "hbm-frozen.json",
        REPORT / "hbm-results.json",
    ]
    return ":".join(digest(f) for f in files)


def previous(k):
    with np.load(RUN / f"hbm-{k}.npz") as f:
        d = dict(f)
    p = d["p"]
    (_, out), _ = policy(
        (p, d["pred"]),
        d["peaks"],
        d["x"],
        d["ok"] & d["multi_ok"],
        d["multi"],
        read("hbm-frozen")["multi"],
    )
    with np.load(RUN / f"cpt-{k}.npz") as raw:
        np.testing.assert_equal(raw["p"], p)
        return raw["x"], float(raw["fs"]), p, out, d["t"], d["y"]


def build(item):
    k, r = item
    if r is None:
        signal, fs, p, pred, t, y = previous(k)
    else:
        with np.load(RUN / f"spv-prior-{k}.npz") as f:
            if f["signal"].item() != r["hashes"]["dat"]:
                raise ValueError("Changed comparator signal")
            p, pred = f["p"], f["pred"]
        signal, fs = waveform(r)
        t, y = reference(k)
    row = dict(patient=np.repeat(k, (pred == 1).sum()), peaks=p[pred == 1])
    for name, (x, ok) in extract(signal, fs, p, pred, True).items():
        row[name] = x
        row[name + "_ok"] = ok
    results = {}
    for tol in (36, 54):
        row[f"ref{tol}"] = labels(p, t, y, tol)[pred == 1]
        results[f"cm{tol}"] = measure(p, t, y, tol, pred)["cm"]
    np.savez_compressed(RUN / f"spv-{k}.npz", **row, **results, p=p, pred=pred, t=t, y=y, stamp=stamp())
    return k


def load(k):
    with np.load(RUN / f"spv-{k}.npz") as f:
        d = dict(f)
    if d.pop("stamp").item() != stamp() or not (d["patient"] == k).all():
        raise ValueError("Stale alignment features")
    return d


def prepare(records):
    with ProcessPoolExecutor(4) as pool:
        for i, k in enumerate(pool.map(build, records.items()), 1):
            if k in TARGETS or i % 20 == 0 or i == len(records):
                print(i, k, flush=True)


def dataset(keys):
    rows = [load(k) for k in keys]
    return {
        n: np.concatenate([r[n] for r in rows])
        for n in rows[0]
        if n not in ("p", "pred", "t", "y", "cm36", "cm54")
    }


if __name__ == "__main__":
    keys = development()
    prepare(dict.fromkeys(keys))
    np.savez(RUN / "spv-development.npz", **dataset(keys))
