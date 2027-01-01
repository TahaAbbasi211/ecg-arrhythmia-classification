"""Audit development controls and lock decisions before scoring further patients."""

import json
from pathlib import Path
import numpy as np
from scripts.amv_data import FILE, select, development
from scripts.amv_cache import load, stamp, TARGETS
from scripts.verify_assets import digest
from src.amv import ROUTES, VIEWS, evidence
from src.research import REPORT, save


def sources():
    files = [FILE, Path("src/amv.py"), Path("scripts/amv_freeze.py"), Path("scripts/amv_data.py")]
    return dict(cache=stamp(), **{f.as_posix(): digest(f) for f in files})


def split():
    new = json.loads(FILE.read_text())
    if new != select():
        raise ValueError("Changed reservation")
    old = development()
    ids = [*old, *new["records"]]
    hashes = [r["hashes"]["dat"] for r in [*old.values(), *new["records"].values()]]
    if len(set(ids)) != len(ids) or len(set(hashes)) != len(ids):
        raise ValueError("Duplicate patient or signal")
    return old, new["records"]


def calibrate(d):
    g, v, u = evidence(d["x"], d["ok"])
    risk = v.min(axis=2) - u[:, None]
    confirmed = (d["ref36"] == 2) & (d["ref54"] == 2)
    limits = []
    summary = []
    for j, mask in enumerate(g.T):
        controls = mask & ~confirmed
        if not controls.any():
            raise ValueError("Missing controls")
        maximum = risk[controls, j].max()
        limit = max(0.0, np.ceil(maximum * 100) / 100 + 0.05)
        limits.append(limit)
        summary.append(
            dict(
                candidates=mask.sum(),
                patients=len(np.unique(d["patient"][mask])),
                controls=controls.sum(),
                control_patients=len(np.unique(d["patient"][controls])),
                maximum=maximum,
            )
        )
    if (g[~confirmed] & (risk[~confirmed] > limits)).any():
        raise ValueError("Unconfirmed change")
    return dict(
        limits=limits, routes=ROUTES, views=VIEWS, calibration=summary, design=TARGETS, sources=sources()
    )


if __name__ == "__main__":
    old, _ = split()
    data = [load(k) for k in old]
    cfg = calibrate(
        {n: np.concatenate([a[n] for a in data]) for n in ("x", "ok", "ref36", "ref54", "patient")}
    )
    print(cfg["calibration"], cfg["limits"])
    save(REPORT / "amv-frozen.json", cfg)
