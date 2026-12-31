"""Calibrate route-specific limits on development records, including unscored calls."""

from pathlib import Path
import numpy as np
from scripts.bcm_cache import dataset, TARGETS
from scripts.verify_assets import digest
from src.bcm import evidence, ROUTES
from src.research import REPORT, save


def sources():
    files = [Path(f"src/{k}.py") for k in ("bcm", "bcm_features", "apv", "apv_features", "ibv_features")]
    files.extend(Path(f"scripts/bcm_{k}.py") for k in ("cache", "train", "data", "native"))
    files.extend(REPORT / f"apv-{k}.json" for k in ("frozen", "results"))
    files.extend([Path("configs/bcm-native.json"), Path("configs/ibv-followup.json")])
    return {f.as_posix(): digest(f) for f in files}


def calibrate(d):
    gates, scores, _ = evidence(d)
    confirmed = (d["ref36"] == 2) & (d["ref54"] == 2)
    floors = np.array([0.0, 0.45, 0.94])
    limits = floors.copy()
    stats = []
    for j in range(len(ROUTES)):
        use = gates[:, j]
        controls = use & ~confirmed
        if not np.isfinite(scores[use, j]).all():
            raise ValueError("Nonfinite development score")
        maximum = None
        if controls.any():
            maximum = float(scores[controls, j].max())
            limits[j] = max(floors[j], (np.ceil(maximum * 1000) + 20) / 1000)
        stats.append(
            dict(
                eligible=int(use.sum()),
                patients=len(np.unique(d["patient"][use])),
                controls=int(controls.sum()),
                control_patients=len(np.unique(d["patient"][controls])),
                maximum=maximum,
            )
        )
    selected = (gates & (scores > limits)).any(axis=1)
    if (selected & ~confirmed).any():
        raise ValueError("Unconfirmed development change")
    return dict(
        sources=sources(), routes=ROUTES, design=TARGETS, floors=floors, limits=limits, calibration=stats
    )


if __name__ == "__main__":
    cfg = calibrate(dataset())
    print(cfg["limits"], cfg["calibration"])
    save(REPORT / "bcm-frozen.json", cfg)
