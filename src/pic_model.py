"""Patient-balanced metric and nearest donor prototypes in polarity-invariant coordinates."""

import numpy as np
from src.nqr_features import NAMES
from src.nqr_model import fit, project

ABS = [NAMES.index(n) for n in ("qrs", "slope", "pre_fit", "post_fit", "next_shape", "prev_shape")]
RES = NAMES.index("residual_0")
OUTPUT = ("vn", "vs", "distance_n", "distance_s", "distance_v", "advantage", "dispersion")


def invariant(x):
    data = x[:, : len(NAMES)].copy()
    if data.shape[1] != len(NAMES):
        raise ValueError("Missing morphology fields")
    data[:, ABS] = np.abs(data[:, ABS])
    data[:, RES:] = np.abs(data[:, RES:])
    return data


def embed(x, metric):
    h = invariant(x)
    scaled = np.clip((h - metric["center"]) / metric["scale"], -4, 4)
    contrasts = project(h, metric)
    return np.column_stack([contrasts, 0.16 * scaled[:, :RES], 0.10 * scaled[:, RES:]])


def train(d):
    x, y, k = d["x"], d["y"], d["patient"]
    metric = fit(invariant(x), y, k)
    z = embed(x, metric)
    banks = []
    for c in range(3):
        owners = np.unique(k[y == c])
        centers = np.array([np.median(z[(y == c) & (k == owner)], axis=0) for owner in owners])
        banks.append(dict(patient=owners, centers=centers))
    return dict(metric=metric, banks=banks, features=NAMES, counts=np.bincount(y), neighbors=5)


def retrieve(x, patient, model):
    if len(patient) != len(x) or model["features"] != NAMES or len(model["banks"]) != 3:
        raise ValueError("Invalid prototype inputs")
    z = embed(x, model["metric"])
    top = model["neighbors"]
    if top < 2:
        raise ValueError("Insufficient independent neighbors")
    distances = []
    for bank in model["banks"]:
        centers = np.asarray(bank["centers"])
        owners = np.asarray(bank["patient"])
        if len(centers) != len(owners) or len(np.unique(owners)) != len(owners) or len(owners) < top:
            raise ValueError("Invalid prototype bank")
        if np.isin(patient, owners).any():
            raise ValueError("Query patient used for metric training")
        if not np.isfinite(centers).all():
            raise ValueError("Invalid prototype")
        d2 = np.sum(z**2, axis=1)[:, None] + np.sum(centers**2, axis=1) - 2 * (z @ centers.T)
        near = np.partition(d2, top - 1, axis=1)[:, :top]
        distances.append(np.sqrt(near.clip(0)))
    n, s, v = [a.mean(1) for a in distances]
    return np.column_stack([z[:, :2], n, s, v, np.minimum(n, s) - v, distances[2].std(1)])
