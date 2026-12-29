"""Train views on development patients and calibrate by domain and candidate source."""

from pathlib import Path
import numpy as np
from scripts.dro_report import read
from scripts.mve_cache import cache, items, group
from scripts.pbd_train import protocol as previous
from scripts.verify_assets import digest
from src.mve import (
    VIEWS,
    fit_branch,
    logits,
    calibrate,
    design,
    probabilities,
    thresholds,
    strata,
    confidence,
)
from src.research import REPORT, save


def protocol():
    source = read("pbd-frozen")["protocol"]
    if previous() != source:
        raise ValueError("Changed upstream inputs")
    paths = [REPORT / ("pbd-" + name + ".json") for name in ("frozen", "summary", "records")]
    paths.extend(
        Path(p)
        for p in (
            "src/pbd_guard.py",
            "src/mve_views.py",
            "src/mve.py",
            "scripts/mve_cache.py",
            "scripts/mve_train.py",
        )
    )
    return dict(
        **{k: source[k] for k in ("fit", "calibration", "held")},
        target=["svdb-852"],
        sources={path.as_posix(): digest(path) for path in paths},
    )


def collect(people):
    rows = []
    for item in items():
        person = group(item)
        if person not in people:
            continue
        with np.load(cache(*item)) as f:
            idx = f["idx"]
            if len(idx):
                rows.append((f["x"], f["prob"], f["y"][idx], np.repeat(person, len(idx))))
    return [np.concatenate(v) for v in zip(*rows, strict=True)]


def train_views(info):
    x, _, y, u = collect(info["fit"])
    print("fit", len(y), len(set(u)), np.bincount(y), flush=True)
    return {name: fit_branch(x, y, u, cols, 171 + i) for i, (name, cols) in enumerate(VIEWS.items())}


def fit_scores(a, y, u, cells):
    models = {}
    for new in (0, 1):
        pool = cells % 2 == new
        initial = np.array([0.5, 0.5, 0.0, -0.5, 0.0]) if new else np.array([0.25, 0.25, 0.5, -0.5, 0.0])
        base = calibrate(a[pool], y[pool], u[pool], initial, 0.006)
        models[str(new)] = base
        use = cells == 2 + new
        models[str(2 + new)] = (
            calibrate(a[use], y[use], u[use], base, 0.02)
            if len(set(u[use])) >= 3 and len(set(y[use] == 1)) == 2
            else base
        )
    return models


def train():
    info = protocol()
    branches = train_views(info)
    x, p, y, u = collect(info["calibration"])
    print("calibration", len(y), len(set(u)), np.bincount(y), flush=True)
    z = logits(x, branches)
    cells = strata(u, p)
    a, sd = design(z, p)
    calibration = fit_scores(a, y, u, cells)
    q = probabilities(z, p, u, calibration)[0]
    # Include the more conservative threshold from patient-exclusive calibration.
    oof = np.empty(len(y))
    for person in np.unique(u):
        test = u == person
        fits = fit_scores(a[~test], y[~test], u[~test], cells[~test])
        oof[test] = probabilities(z[test], p[test], u[test], fits)[0]
    limits = thresholds(np.maximum(q, oof), sd, cells, y)
    # Audit the train and calibration scores together, never the held cohort.
    xf, pf, yf, uf = collect(info["fit"])
    zf = logits(xf, branches)
    qf, sdf, cf = probabilities(zf, pf, uf, calibration)
    limits = np.maximum(limits, thresholds(qf, sdf, cf, yf))
    for cell in range(4):
        select = cells == cell
        use = select & (confidence(q, sd) > limits[cell])
        print(
            cell, limits[cell], np.bincount(y[select]), np.bincount(y[use]), len(set(u[use])), flush=True
        )
    return dict(
        protocol=info,
        branches=branches,
        calibration=calibration,
        limits=limits,
        training=dict(
            fit=len(yf), calibration=len(y), fit_groups=len(set(uf)), calibration_groups=len(set(u))
        ),
    )


if __name__ == "__main__":
    save(REPORT / "mve-frozen.json", train())
