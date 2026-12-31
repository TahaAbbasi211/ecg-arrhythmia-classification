"""Cross-patient prototypes for narrow, wide and atypical complexes."""

import numpy as np
from scipy.spatial.distance import cdist


def descriptor(d):
    features = np.column_stack(
        [
            np.log(np.maximum(0.1, d["height"])),
            d["normal"],
            d["wide"],
            d["slope"],
            np.log(np.maximum(0.1, d["broad"])),
            d["left"],
            d["right"],
        ]
    )
    scale = np.array([1.3, 0.7, 0.9, 0.55, 0.65, 1, 1])
    return np.column_stack((d["shape"] * 0.65, np.clip(features, -2, 2) * scale)).round(5)


def prototypes(d):
    x = descriptor(d)
    ids = d["patient"]
    y = d["ref36"]
    ok = d["donor"] & d["valid"] & (y == d["ref54"])
    owners, labels, centers = [], [], []
    for k in np.unique(ids[ok]):
        for c in range(3):
            values = x[ok & (ids == k) & (y == c)]
            if not len(values):
                continue
            # Cover distinct shapes, then fit a robust prototype to each group.
            seeds = [np.median(values, axis=0)]
            for _ in range(2):
                distance = cdist(values, seeds).min(axis=1)
                if distance.max() < 0.6:
                    break
                seeds.append(values[distance.argmax()])
            groups = cdist(values, seeds).argmin(axis=1)
            for i in np.unique(groups):
                centers.append(np.median(values[groups == i], axis=0).round(5))
                owners.append(str(k))
                labels.append(c)
    return dict(patient=owners, label=labels, x=np.array(centers))


def retrieve(d, patient, bank):
    x = descriptor(d)
    query = np.broadcast_to(patient, (len(x),))
    owners = np.asarray(bank["patient"])
    y = np.asarray(bank["label"])
    archive = np.asarray(bank["x"])
    out = {}
    for c, key in enumerate(("dist_n", "dist_s", "dist_v")):
        people = np.unique(owners[y == c])
        if len(people) < 5:
            raise ValueError("Insufficient independent prototypes")
        dist = np.empty((len(x), len(people)))
        for j, k in enumerate(people):
            other = archive[(owners == k) & (y == c)]
            dist[:, j] = cdist(x, other).min(axis=1)
            dist[query == k, j] = np.inf
        out[key] = np.partition(dist, 3, axis=1)[:, :4].mean(axis=1)
    out["margin"] = np.minimum(out["dist_s"], out["dist_n"]) - out["dist_v"]
    return out
