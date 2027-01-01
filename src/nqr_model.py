"""Patient-balanced discriminants with rhythm interactions and within-class patient penalties."""

import numpy as np
from src.nqr_features import NAMES, SHAPE, RHYTHM


def design(x, center, scale, condition):
    z = np.clip((x - center) / scale, -4, 4)
    if not condition:
        return z
    morphology = np.column_stack([z[:, : len(SHAPE)], z[:, len(SHAPE) + len(RHYTHM) :]])
    # Distinguish an early compensated cycle from a shortened or unstable one.
    a, b, c = x[:, len(SHAPE) : len(SHAPE) + 3].T
    contrast = np.tanh(2 * (b - a))
    shortening = np.tanh(3 * (2 - c))
    return np.column_stack([z, morphology * contrast[:, None], morphology * shortening[:, None]])


def fit(x, y, patient, condition=True, penalty=2.0):
    center = np.median(x, axis=0)
    scale = np.maximum(0.01, np.percentile(x, 75, axis=0) - np.percentile(x, 25, axis=0))
    z = design(x, center, scale, condition)
    if set(y) != {0, 1, 2} or not np.isfinite(z).all():
        raise ValueError("Missing classes or nonfinite features")
    gram = np.zeros((z.shape[1], z.shape[1]))
    means = []
    for c in range(3):
        data = z[y == c]
        _, owner, counts = np.unique(patient[y == c], return_inverse=True, return_counts=True)
        centers = np.zeros((len(counts), z.shape[1]))
        np.add.at(centers, owner, data)
        centers /= counts[:, None]
        mu = centers.mean(0)
        means.append(mu)
        # Each patient gets the same weight within a class. Penalize variation
        # of patient means around their own class center, preserving class contrasts.
        u = (data - mu) / np.sqrt(counts[owner, None])
        v = centers - mu
        gram += (u.T @ u + penalty * v.T @ v) / len(counts)
    means = np.asarray(means)
    direction = np.linalg.solve(gram + 0.25 * np.eye(len(gram)), (means[2] - means[:2]).T)
    delta = (means[2] - means[:2]) @ direction
    coef = direction / np.diag(delta).clip(1e-8)
    bias = -np.diag((means[2] + means[:2]) @ coef) / 2
    return dict(center=center, scale=scale, condition=condition, penalty=penalty, coef=coef, bias=bias)


def project(x, model):
    z = design(x, np.asarray(model["center"]), np.asarray(model["scale"]), model["condition"])
    return z @ np.asarray(model["coef"]) + np.asarray(model["bias"])


def train(d):
    x, y, k = d["x"], d["y"], d["patient"]
    return dict(
        names=NAMES,
        patients=np.unique(k),
        counts=np.bincount(y),
        full=fit(x, y, k),
        unconditioned=fit(x, y, k, condition=False),
        unpenalized=fit(x, y, k, penalty=0),
    )
