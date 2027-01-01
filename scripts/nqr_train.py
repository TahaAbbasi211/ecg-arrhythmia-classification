"""Fit transferable projections and exclude negative development controls at both tolerances."""

from pathlib import Path
import numpy as np
from scripts.nqr_data import FILE, select
from scripts.nqr_cache import TARGETS, development, dataset
from scripts.nqr_donors import donors
from scripts.verify_assets import digest
from src.nqr_model import train
from src.nqr import evidence, ROUTES
from src.research import REPORT, save
import json


def sources():
    files = [
        Path(f"src/{k}.py")
        for k in ("nqr", "nqr_model", "nqr_features", "cpt", "cpt_features", "cpt_transfer")
    ]
    files.extend(Path(f"scripts/nqr_{k}.py") for k in ("donors", "cache", "data", "train"))
    files.extend([FILE, Path("scripts/cpt_cache.py"), Path("scripts/cpt_inputs.py")])
    files.extend(REPORT / f"cpt-{k}.json" for k in ("frozen", "results", "replication", "strict"))
    return {f.as_posix(): digest(f) for f in files}


def calibrate(d, model):
    g, s, _ = evidence(d["x"], d["ok"], model["full"])
    confirmed = (d["ref36"] == 2) & (d["ref54"] == 2)
    floors = [-0.02, 0.05, 0.15]
    stats = []
    limits = []
    for j, floor in enumerate(floors):
        ix = g[:, j]
        controls = ix & ~confirmed
        if not controls.any():
            raise ValueError("No controls for this route")
        m = s[controls, j].max()
        limit = max(floor, np.ceil(1000 * m) / 1000 + 0.015)
        limits.append(limit)
        stats.append(
            dict(
                eligible=int(ix.sum()),
                patients=len(np.unique(d["patient"][ix])),
                controls=int(controls.sum()),
                control_patients=len(np.unique(d["patient"][controls])),
                maximum=m,
            )
        )
    if (g[~confirmed] & (s[~confirmed] > limits)).any():
        raise ValueError("Development change lacks confirmation")
    return dict(routes=ROUTES, limits=limits, floors=floors, calibration=stats)


if __name__ == "__main__":
    data = select()
    if data != json.loads(FILE.read_text()):
        raise ValueError("Changed reservation")
    model = train(donors())
    keys = set(development())
    held = set(data["records"])
    if keys & held or set(model["patients"]) & (keys | held):
        raise ValueError("Patient overlap")
    d = dataset()
    result = calibrate(d, model)
    print(result)
    g, s, _ = evidence(d["x"], d["ok"], model["full"])
    selected = (g & (s > result["limits"])).any(axis=1)
    print(np.unique(d["patient"][selected], return_counts=True))
    save(REPORT / "nqr-frozen.json", dict(result, model=model, design=TARGETS, sources=sources()))
