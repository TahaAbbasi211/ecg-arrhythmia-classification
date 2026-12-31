"""Calibrate each morphology route against worst non-V evidence per patient."""

from pathlib import Path
import numpy as np
from scripts.vq_development import TARGET, dataset
from scripts.verify_assets import digest
from src.vq import evidence, ROUTES
from src.research import REPORT, save


def sources():
    paths = [
        *[Path(f"src/{k}.py") for k in ("vq", "vq_features", "regime", "rsn", "arr")],
        *[Path(f"scripts/vq_{k}.py") for k in ("data", "development", "cache", "train")],
        *[REPORT / f"regime-{k}.json" for k in ("guard", "guard-results", "frozen")],
    ]
    return {p.as_posix(): digest(p) for p in paths}


def fit(d):
    score, valid, _ = evidence(d)
    patient = d["patient"]
    groups, ix = np.unique(patient, return_inverse=True)
    non_v = (d["ref36"] != 2) | (d["ref54"] != 2)
    maxima = np.full((len(groups), len(ROUTES)), -np.inf)
    np.maximum.at(maxima, ix, np.where(valid & non_v[:, None], score, -np.inf))

    def limits(mask):
        worst = maxima[mask].max(axis=0)
        if not np.isfinite(worst).all():
            raise ValueError("Insufficient negative controls")
        return np.ceil(worst * 100) / 100 + 0.05

    other = groups != TARGET
    cutoff = limits(other)
    held = np.stack([limits(other & (groups != k)) for k in groups])
    selected = (valid & (score > held[ix])).any(axis=1) & other[ix]
    return dict(
        sources=sources(),
        excluded=TARGET,
        calibration_patients=int(other.sum()),
        routes=ROUTES,
        limits=cutoff,
        negative_patients=np.isfinite(maxima[other]).sum(axis=0),
        omitted_patient_check=dict(
            changes=int(selected.sum()),
            unsafe=int((selected & non_v).sum()),
            patients=np.unique(patient[selected & non_v]).tolist(),
            minimum_limits=held.min(axis=0),
        ),
    )


if __name__ == "__main__":
    frozen = fit(dataset())
    print({k: v for k, v in frozen.items() if k != "sources"})
    save(REPORT / "vq-frozen.json", frozen)
