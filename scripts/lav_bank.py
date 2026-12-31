"""Freeze a patient-capped archive using only development annotations."""

import numpy as np
from scripts.lav_cache import TARGETS, dataset
from src.lav_retrieval import descriptor
from src.research import REPORT, save


def fit(d):
    x = descriptor(d)
    ids = d["patient"]
    y = d["ref36"]
    allowed = (
        ~np.isin(ids, TARGETS)
        & (d["ref54"] == y)
        & (d["snr"] >= 2)
        & (d["l"] > 0.3)
        & (d["l"] < 0.95)
        & (d["r"] > 1)
        & (d["r"] < 1.75)
    )
    take = []
    for k in np.unique(ids[allowed]):
        for label in range(3):
            ix = np.flatnonzero(allowed & (ids == k) & (y == label))
            take.extend(ix[np.linspace(0, len(ix) - 1, min(12, len(ix)), dtype=int)])
    return dict(x=x[take], patient=ids[take], label=y[take])


if __name__ == "__main__":
    bank = fit(dataset())
    print(
        [(len(set(bank["patient"][bank["label"] == j])), (bank["label"] == j).sum()) for j in range(3)]
    )
    save(REPORT / "lav-bank.json", bank)
