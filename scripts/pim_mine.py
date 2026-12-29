"""Mine patient-specific code centroids with adaptive splitting on training data."""

import numpy as np
from scripts.arr_cache import split
from scripts.dro_report import read
from scripts.mvr_train import dataset
from scripts.pim_train import targets
from scripts.verify_assets import digest
from src.pim import encode
from src.research import REPORT, save


def centers(h, budget=4):
    """Split heterogeneous groups along their principal direction."""
    if len(h) < 3:
        return []
    if len(h) >= 12 and budget > 1:
        x = h - h.mean(0)
        values, vectors = np.linalg.eigh(x.T @ x / len(x))
        if values[-1] > 0.18:
            order = np.argsort(x @ vectors[:, -1], kind="stable")
            return [center for ix in np.array_split(order, 2) for center in centers(h[ix], budget // 2)]
    return [h.mean(0)]


def mine(train, model):
    x, y, u = train
    if set(u) != set(split()["train"]) or model["roles"] != split():
        raise ValueError("Invalid prototype donors")
    h, prob = encode(x, model)
    y = targets(y)
    bank = {}
    for j, c in enumerate("NSV"):
        donors = {}
        for patient in sorted(set(u[y == j])):
            mask = (u == patient) & (y == j)
            parts = [h[mask]]
            if j == 0:
                # Preserve near-boundary negatives separately from ordinary beats.
                high = np.maximum(prob["S"], prob["V"])[mask] > 0.2
                parts = [h[mask][high], h[mask][~high]]
            row = [v for part in parts for v in centers(part)]
            if row:
                donors[str(patient)] = row
        bank[c] = donors
    return dict(bank=bank, encoder=digest(REPORT / "pim-frozen.json"))


if __name__ == "__main__":
    save(REPORT / "pim-bank.json", mine(dataset("train"), read("pim-frozen")))
