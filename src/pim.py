"""Patient-relative morphology encoder for offline single-lead rescue."""

import numpy as np
from scipy.special import expit
from scipy.spatial.distance import cdist
from src.mvr import FIELDS

INPUTS = (
    "pre",
    "post",
    "sum",
    "scatter",
    "stable_previous",
    "stable_following",
    "normal_shape",
    "normal_slope",
    "amplitude_ratio",
    "local_shape",
    "relative_width",
    "relative_slope",
    "relative_polarity",
    "late_energy",
    "early_energy",
    "contrast",
    "concentration",
    "votes",
    "ventricular_shape",
    "nearby",
)


def features(x):
    if x.ndim != 2 or x.shape[1] != len(FIELDS) or not np.isfinite(x).all():
        raise ValueError("Invalid morphology input")
    return x[:, [FIELDS.index(c) for c in INPUTS]]


def encode(x, model):
    if list(model["inputs"]) != list(INPUTS):
        raise ValueError("Incompatible encoder")
    h = np.clip((features(x) - model["center"]) / model["scale"], -5, 5)
    for weight, bias in model["layers"]:
        h = np.tanh(h @ np.asarray(weight).T + bias)
    logits = h @ np.asarray(model["head"][0]).T + model["head"][1]
    result = {}
    for j, c in enumerate("SV", 1):
        gap = logits[:, j] - np.logaddexp(logits[:, 0], logits[:, 3 - j])
        slope, offset = model[c]["calibration"]
        result[c] = expit(gap * slope + offset)
    return h, result


def retrieve(h, donors, neighbors=5):
    """Construct a local prototype with at most one vote per training patient."""
    if len(donors) < neighbors or neighbors < 2:
        raise ValueError("Insufficient independent donors")
    bank = np.concatenate(list(donors.values()))
    starts = np.cumsum([0] + [len(row) for row in donors.values()])
    if np.any(np.diff(starts) == 0):
        raise ValueError("Empty donor")
    distances = cdist(h, bank)
    best = np.minimum.reduceat(distances, starts[:-1], axis=1)
    indices = np.argsort(best, axis=1, kind="stable")[:, :neighbors]
    d = np.take_along_axis(best, indices, axis=1)
    winner = np.empty_like(indices)
    for i, (start, end) in enumerate(zip(starts[:-1], starts[1:], strict=True)):
        rows, cols = np.where(indices == i)
        winner[rows, cols] = start + distances[rows, start:end].argmin(1)
    # Adapt the radius to the five closest independent donors.
    wt = np.exp(-((d / np.maximum(d[:, -1:], 1e-6)) ** 2))
    centroid = (bank[winner] * wt[:, :, None]).sum(1) / wt.sum(1, keepdims=True)
    return 0.5 * (d.mean(1) + np.linalg.norm(h - centroid, axis=1))


def distances(h, bank):
    return {c: retrieve(h, bank[c]) for c in "NSV"}
