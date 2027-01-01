"""Bound route thresholds using prior patients. Never read the independent grids here."""

from pathlib import Path
import numpy as np
from scripts.avd_cache import CACHE, load, targets, development, REPORT, read, digest
from scripts.avd_reserve import FILE
from scripts.avd_train import sources
from src.avd_guard import ROUTES, evidence
from src.research import save

FLOORS = (3.25, 4.8, 5.75, 5.85, 5.5, 5.5, 5.6, 4.25, 3.5)


def inputs():
    if read("avd-trees")["sources"] != sources():
        raise ValueError("Training sources changed")
    files = [
        Path("src/avd_guard.py"),
        Path("scripts/avd_calibrate.py"),
        Path("scripts/avd_reserve.py"),
        FILE,
        REPORT / "avd-trees.json",
    ]
    return {p.as_posix(): digest(p) for p in files}


def scores(k, version):
    with np.load(CACHE / f"score-{k}.npz") as f:
        if f["version"].item() != version:
            raise ValueError("Changed trees")
        return f["score"]


def thresholds(control):
    return np.maximum(FLOORS, np.ceil(control.max(0) * 100) / 100 + 0.15)


def fit():
    paths = inputs()
    version = paths[(REPORT / "avd-trees.json").as_posix()]
    target = targets()
    keys = list(target) + list(development())
    if len(set(keys)) != 775:
        raise ValueError("Overlapping samples")
    control = np.full((len(keys), len(ROUTES)), -np.inf)
    rows = []
    for i, k in enumerate(keys):
        d = load(k)
        route, value = evidence(d["x"], scores(k, version))
        a, b = d["ref36"], d["ref54"]
        protect = np.where(d["types"] == 2, (a == 2) | (b == 2), (a != 2) | (b != 2))
        keep = route >= 0
        negative = keep & protect
        np.maximum.at(control[i], route[negative], value[negative])
        rows.append((np.full(keep.sum(), i), route[keep], value[keep], protect[keep]))
    owner, r, z, bad = map(np.concatenate, zip(*rows, strict=True))
    limits = thresholds(control)

    def count(active):
        return dict(
            total=active.sum(),
            unsafe=(active & bad).sum(),
            target=(active & (owner < len(target))).sum(),
            per_route=np.bincount(r[active], minlength=len(ROUTES)),
        )

    full = z > limits[r]
    if (full & bad).any():
        raise ValueError("Unprotected development change")
    loo = full.copy()
    for i in np.unique(control.argmax(0)):
        alt = thresholds(np.delete(control, i, axis=0))
        m = owner == i
        loo[m] = z[m] > alt[r[m]]
    return dict(
        routes=ROUTES,
        floors=FLOORS,
        limits=limits,
        controls=np.isfinite(control).sum(0),
        full=count(full),
        omit_targets=count(z > thresholds(control[len(target) :])[r]),
        leave_one_out=count(loo),
        sources=paths,
    )


if __name__ == "__main__":
    cfg = fit()
    print({k: v for k, v in cfg.items() if k != "sources"})
    save(REPORT / "avd-frozen.json", cfg)
