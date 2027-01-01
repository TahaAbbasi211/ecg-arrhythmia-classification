"""Calibrate continuous route scores on prior patients and freeze the comparison."""

import json
from pathlib import Path
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import GroupKFold
from scripts.cmr_cache import dataset, stamp, TARGETS
from scripts.cmr_data import FILE, select, development
from scripts.verify_assets import digest
from src.cmr import scores, ROUTES, policy
from src.research import REPORT, save


def sources():
    files = [
        FILE,
        Path("scripts/cmr_data.py"),
        Path("scripts/cmr_freeze.py"),
        Path("src/cmr.py"),
        REPORT / "amv-final.json",
    ]
    return dict(cache=stamp(), **{f.as_posix(): digest(f) for f in files})


def split():
    new = json.loads(FILE.read_text())
    if new != select():
        raise ValueError("Changed reservation")
    old = development()
    fresh = new["records"]
    hashes = [r["hashes"]["dat"] for r in [*old.values(), *fresh.values()]]
    if old.keys() & fresh.keys() or len(set(hashes)) != len(hashes):
        raise ValueError("Duplicate patient or signal")
    return old, fresh


def fit(z, y, keys):
    if not y.any() or y.all():
        raise ValueError("Need positive examples and controls")
    limits = np.ceil(100 * z[~y].max(axis=0)) / 100 + 0.02
    margin = (z - limits).max(axis=1)
    _, owner, size = np.unique(keys, return_inverse=True, return_counts=True)
    model = IsotonicRegression(out_of_bounds="clip").fit(margin, y, sample_weight=1 / size[owner])
    return dict(routes=ROUTES, limits=limits, knots=model.X_thresholds_, values=model.y_thresholds_)


def crossfit(z, y, keys):
    folds = []
    for train, test in GroupKFold(5).split(z, y, keys):
        cfg = fit(z[train], y[train], keys[train])
        margin = (z[test] - cfg["limits"]).max(axis=1)
        prob = np.interp(margin, cfg["knots"], cfg["values"])
        keep = (margin > 0) & (prob >= 0.90)
        folds.append(
            dict(
                patients=np.unique(keys[test]),
                eligible=len(test),
                confirmed=y[test].sum(),
                recovered=(keep & y[test]).sum(),
                other=(keep & ~y[test]).sum(),
                squared_error=np.sum((prob - y[test]) ** 2),
            )
        )
    return folds


if __name__ == "__main__":
    old, new = split()
    d = dataset()
    mask, raw, u = scores(d["x"], d["ok"])
    z = raw[mask] - u[mask, None]
    y = (d["ref36"][mask] == 2) & (d["ref54"][mask] == 2)
    keys = d["patient"][mask]
    cfg = fit(z, y, keys)
    grid = np.arange(len(mask)), np.ones(len(mask), int)
    _, info = policy(grid, grid[0], d["x"], d["ok"], cfg)
    selected = info["active"][mask]
    if (selected & ~y).any():
        raise ValueError("Unconfirmed development change")
    print(cfg["limits"], np.unique(keys[selected], return_counts=True))
    save(
        REPORT / "cmr-frozen.json",
        dict(
            cfg,
            design=TARGETS,
            development=len(old),
            held=len(new),
            eligible=len(y),
            controls=(~y).sum(),
            folds=crossfit(z, y, keys),
            sources=sources(),
        ),
    )
