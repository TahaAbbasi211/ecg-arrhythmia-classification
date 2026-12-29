"""Patient-level dispersion and paired bootstrap from the published candidate losses."""

from pathlib import Path
import numpy as np
from scripts.dro_report import read
from scripts.pbd_cache import group, EXCLUDE, held_hours, tasks
from scripts.pbd_report import original, PROBS, sensitivity
from scripts.verify_assets import digest
from src.research import REPORT, save

DRAWS = 10000
SEED = 3077


def profile(archive, items):
    patients = {}
    for d, k in items:
        row = archive[d][k]["36"]
        if row["candidates"]:
            name = group(original((d, k)))
            patients.setdefault(name, []).append([row["candidates"], *row["loss"]])
    totals = np.array([np.sum(v, axis=0) for v in patients.values()])
    # Average within participants first, then resample whole participants in pairs.
    loss = (totals[:, 1:] / totals[:, :1]).reshape(len(totals), 2, len(PROBS))
    draws = np.random.default_rng(SEED).integers(len(totals), size=(DRAWS, len(totals)))
    info = {}
    for i, key in enumerate(("nll", "brier")):
        values = loss[:, i, :]
        stats = {}
        for j, mode in enumerate(PROBS):
            v = values[:, j]
            delta = v - values[:, 0]
            stats[mode] = dict(
                mean=v.mean(),
                worst=v.max(),
                p90=np.quantile(v, 0.9),
                worse=int((delta > 0).sum()),
                delta95=np.quantile(delta[draws].mean(1), [0.025, 0.975]),
            )
        info[key] = stats
    return dict(patients=len(patients), candidates=int(totals[:, 0].sum()), **info)


def run(archive):
    held = set(read("pbd-frozen")["protocol"]["held"])
    test = [r for r in tasks() if group(r) in held]
    parts = dict(
        independent=test,
        independent_without_largest=[r for r in test if group(r) != EXCLUDE],
        svdb=[r for r in test if r[0] == "svdb"],
        ltstdb_all=[r for r in test if group(r).startswith("ltstdb-")],
        refit=sensitivity(),
        reserved=held_hours(),
    )
    return {key: profile(archive, items) for key, items in parts.items()}


if __name__ == "__main__":
    paths = [Path("scripts/pbd_risk.py"), REPORT / "pbd-summary.json", REPORT / "pbd-records.json"]
    save(
        REPORT / "pbd-risk.json",
        dict(
            groups=run(read("pbd-records")),
            draws=DRAWS,
            seed=SEED,
            sources={path.as_posix(): digest(path) for path in paths},
        ),
    )
