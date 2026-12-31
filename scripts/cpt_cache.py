"""Restore residual native S calls from frozen upstream predictions."""

import json
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from scripts.apv_native import cached, transfer, waveform, reserve
from scripts.bcm_native import FILE
from scripts.bcm_cache import native_row as previous
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.bcm import policy
from src.research import REPORT, RUN

TARGETS = ("p09355", "p00802", "p07991")


def development():
    return transfer() | reserve()["records"] | json.loads(FILE.read_text())["records"]


def stamp():
    paths = [Path("scripts/cpt_cache.py"), REPORT / "bcm-frozen.json", REPORT / "bcm-results.json"]
    return ":".join(digest(p) for p in paths)


def residual(grid, d):
    updated = policy(grid, d, read("bcm-frozen"))[0]["adaptive"]
    keep = updated[1][grid[1] == 1] == 1
    return updated, {k: v[keep] for k, v in d.items()}


def build(item):
    k, r = item
    d, (p, pred, t, y) = previous(item)
    grid, d = residual((p, pred), d)
    q, calls, _, _ = cached(k)
    x, fs = waveform(r)
    np.savez(
        RUN / f"cpt-{k}.npz",
        **d,
        q=q,
        calls=calls,
        x=x,
        fs=fs,
        p=grid[0],
        pred=grid[1],
        t=t,
        y=y,
        stamp=stamp(),
    )
    return k


def load(k):
    with np.load(RUN / f"cpt-{k}.npz") as f:
        row = dict(f)
    if row.pop("stamp").item() != stamp():
        raise ValueError("Stale native inputs")
    return row


if __name__ == "__main__":
    jobs = sorted(development().items(), key=lambda kv: kv[0] not in TARGETS)
    with ProcessPoolExecutor(2) as pool:
        for i, k in enumerate(pool.map(build, jobs), 1):
            print(i, k, flush=True)
