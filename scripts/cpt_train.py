"""Fit patient-balanced models and calibrate against adverse shifts of negative evidence."""

from pathlib import Path
import numpy as np
from scripts.cpt_cache import TARGETS, development
from scripts.cpt_native import FILE, reserve
from scripts.cpt_inputs import dataset
from scripts.cpt_donors import donors
from scripts.verify_assets import digest
from src.cpt import ROUTES, variants, evidence
from src.cpt_transfer import fit, transfer
from src.research import REPORT, save


def sources():
    files = [Path(f"src/{k}.py") for k in ("cpt", "cpt_transfer", "cpt_features", "bcm", "bcm_features")]
    files.extend(Path(f"scripts/cpt_{k}.py") for k in ("cache", "native", "inputs", "donors", "train"))
    files.extend(
        [
            FILE,
            Path("configs/bcm-native.json"),
            Path("configs/ibv-followup.json"),
            REPORT / "bcm-results.json",
            REPORT / "bcm-frozen.json",
            REPORT / "ibv-bank.json",
        ]
    )
    return {f.as_posix(): digest(f) for f in files}


def calibrate(d, y, patients):
    if not np.isfinite(np.column_stack(list(d.values()))).all():
        raise ValueError("Invalid transfer features")
    gates, scores = evidence(d)
    worst = np.full_like(scores, -np.inf)
    for _, trial in variants(d):
        g, s = evidence(trial)
        worst = np.maximum(worst, np.where(g, s, -np.inf))
    limits = []
    stats = []
    floors = [-0.1, 0.35, 1.3]
    for j, floor in enumerate(floors):
        controls = np.isfinite(worst[:, j]) & ~y
        if not controls.any():
            raise ValueError("Missing negative calibration support")
        maximum = worst[controls, j].max()
        limits.append(max(floor, (np.ceil(maximum * 1000) + 10) / 1000))
        stats.append(
            dict(
                eligible=int(gates[:, j].sum()),
                patients=len(np.unique(patients[gates[:, j]])),
                controls=int(controls.sum()),
                negative_patients=len(np.unique(patients[controls])),
                maximum=maximum,
            )
        )
    if (worst[~y] > limits).any():
        raise ValueError("Unconfirmed calibration change")
    return dict(routes=ROUTES, limits=limits, floors=floors, calibration=stats)


if __name__ == "__main__":
    data = donors()
    patients = set(development())
    held = set(reserve()["records"])
    if patients & held or set(data["patient"]) & (patients | held):
        raise ValueError("Patient overlap")
    model = fit(data["x"], data["y"], data["patient"])
    a = dataset()
    d = transfer(a["features"], a["ok"], model)
    confirmed = (a["ref36"] == 2) & (a["ref54"] == 2)
    result = calibrate(d, confirmed, a["patient"])
    print(result, flush=True)
    save(REPORT / "cpt-frozen.json", dict(result, sources=sources(), model=model, design=TARGETS))
