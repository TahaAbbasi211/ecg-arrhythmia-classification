"""Retrieve contrasts against distinct other patients in a fixed development archive."""

import numpy as np
from scipy.spatial.distance import cdist


def descriptor(d):
    """Fixed-scale QRS and template residuals with a small amount of timing context."""
    detail = np.column_stack(
        [
            d["relative"] - 0.99,
            d["amplitude"] - 1,
            0.6 * (d["width"] - 1),
            2 * (1 - d["normal_fit"]),
            2 * (1 - d["local_fit"]),
            1 - d["derivative"],
            0.4 * d["pcorr"],
            d["l"] - 0.7,
            d["r"] - 1.3,
        ]
    )
    return np.column_stack([d["shape"], np.clip(detail, -1, 1)]).round(6)


def retrieve(d, patient, bank):
    """Use one nearest example per patient and average the best three distances."""
    x = descriptor(d)
    ids = np.asarray(bank["patient"])
    label = np.asarray(bank["label"])
    archive = np.asarray(bank["x"])
    query = np.broadcast_to(patient, (len(x),))
    out = {}
    for cls, name in ((2, "v_distance"), (1, "s_distance"), (0, "n_distance")):
        dist = []
        for owner in np.unique(ids[label == cls]):
            other = archive[(ids == owner) & (label == cls)]
            best = cdist(x, other).min(axis=1)
            best[query == owner] = np.inf
            dist.append(best)
        if len(dist) < 4:
            raise ValueError("Insufficient independent donors")
        out[name] = np.partition(np.stack(dist, axis=1), 2, axis=1)[:, :3].mean(axis=1)
    out["contrast"] = np.minimum(out["s_distance"], out["n_distance"]) - out["v_distance"]
    return out
