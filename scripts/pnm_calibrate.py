"""Bound risk by the highest unsafe score across patients, folds and matching tolerances."""

from pathlib import Path
import json
import numpy as np
from scripts.pnm_train import CACHE, MODEL, REPORT, split, sources, digest, save
from scripts.pnm_reserve import independent, PATH
from src.pnm import evidence, decide, ROUTES

FROZEN = REPORT / "pnm-frozen.json"
FLOORS = {
    "reject": (4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 1.75, 4.0),
    "normal": (6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 6.0, 4.0, 6.0),
}


def inputs():
    files = [
        MODEL,
        PATH,
        Path("scripts/pnm_calibrate.py"),
        Path("scripts/pnm_reserve.py"),
        Path("src/pnm.py"),
    ]
    return {p.as_posix(): digest(p) for p in files}


def grid():
    if json.loads(MODEL.read_text())["sources"] != sources():
        raise ValueError("Changed training inputs")
    parts = split()
    if set(independent()).intersection(set().union(*parts.values())):
        raise ValueError("Patient overlap")
    rows = []
    for group, keys in parts.items():
        with np.load(CACHE / f"grid-{group}.npz") as f:
            data = dict(f)
        if data["version"].item() != digest(MODEL) or not set(data["owner"]) <= set(keys):
            raise ValueError("Invalid cached scores")
        rows.append([data[n] for n in ("x", "a", "b", "owner", "z", "cv")])
    return tuple(map(np.concatenate, zip(*rows, strict=True)))


def fit(x, a, b, owner, z, cv):
    # Protect a true V at either tolerance. A restored N must have no scored
    # non-N match at either tolerance. Q and uncovered predictions are unscored.
    harmful = dict(reject=(a == 2) | (b == 2), normal=~(np.isin(a, [0, 4, 7]) & np.isin(b, [0, 4, 7])))
    model, fold = [evidence(x, s, owner) for s in (z, cv)]
    r = model["route"]
    cfg = dict(routes=ROUTES)
    counts = {}
    for task, negative in harmful.items():
        values = np.maximum(model[task], fold[task])
        cfg[task] = []
        counts[task] = []
        for i, floor in enumerate(FLOORS[task]):
            risk = (r == i) & negative
            worst = values[risk].max(initial=-np.inf)
            cfg[task].append(max(floor, np.ceil(worst * 100) / 100 + 0.15))
            counts[task].append(len(np.unique(owner[risk])))
    for scores in (z, cv):
        info = decide(x, scores, cfg, owner)
        if (info["active"] & harmful["reject"]).any() or (info["restore"] & harmful["normal"]).any():
            raise ValueError("Unprotected calibration event")
    return cfg, counts


if __name__ == "__main__":
    data = grid()
    cfg, counts = fit(*data)
    print(cfg, counts)
    save(FROZEN, dict(sources=inputs(), config=cfg, control_patients=counts, floors=FLOORS))
