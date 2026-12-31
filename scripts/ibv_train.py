"""Build the cross-patient archive and verify limits against development controls."""

from pathlib import Path
import numpy as np
from scripts.ibv_cache import dataset, TARGETS
from scripts.verify_assets import digest
from src.ibv_retrieval import prototypes, retrieve
from src.ibv import ROUTES, evidence
from src.research import REPORT, save


def sources():
    files = [
        Path(f"src/{k}.py") for k in ("ibv", "ibv_features", "ibv_retrieval", "mcg", "mcg_features")
    ]
    files.extend(Path(f"scripts/ibv_{k}.py") for k in ("cache", "train", "data"))
    files.extend(REPORT / f"{k}.json" for k in ("ibv-bank", "mcg-results", "mcg-frozen", "lav-bank"))
    return {f.as_posix(): digest(f) for f in files}


def fit(d):
    gates, scores, _, _ = evidence(d)
    confirmed = (d["ref36"] == 2) & (d["ref54"] == 2)
    controls = gates & (~confirmed & ~np.isin(d["patient"], TARGETS))[:, None]
    # Predefined minimum margins even if a route has no eligible controls.
    limits = np.array([0.05, 0.01, 0.8])
    maxima = []
    for j in range(len(ROUTES)):
        values = scores[controls[:, j], j]
        maxima.append(float(values.max()) if len(values) else None)
        if len(values):
            limits[j] = max(limits[j], (np.ceil(values.max() * 1000) + 2) / 1000)
    changes = (gates & (scores > limits)).any(axis=1)
    if (changes & ~confirmed).any():
        raise ValueError("Unconfirmed development change")
    return dict(
        sources=sources(),
        routes=ROUTES,
        limits=limits,
        excluded=TARGETS,
        negatives=controls.sum(axis=0),
        max_negative=maxima,
        negative_patients=[len(np.unique(d["patient"][ix])) for ix in controls.T],
    )


if __name__ == "__main__":
    d = dataset()
    bank = prototypes(d)
    if set(bank["patient"]) & set(TARGETS):
        raise ValueError("Design case in donor bank")
    save(REPORT / "ibv-bank.json", bank)
    d = {k: v[~d["donor"]] for k, v in d.items()}
    d.update(retrieve(d, d["patient"], bank))
    cfg = fit(d)
    print({k: v for k, v in cfg.items() if k != "sources"})
    save(REPORT / "ibv-frozen.json", cfg)
