"""Offline N, S, V, fusion and artifact screening on classified candidates."""

import numpy as np
from src.ns_rhythm import features

LABELS = ("N", "S", "V", "F", "X")


def accept(proposal, p, minimum, limit):
    """A positive result authorizes one proposed S to N change."""
    proposal, p = np.asarray(proposal), np.asarray(p)
    if proposal.ndim != 1 or proposal.dtype != bool or p.shape != (len(proposal), 5):
        raise ValueError("Invalid change proposal or score matrix")
    if not ((p >= 0) & (p <= 1)).all() or not np.allclose(p.sum(1), 1, rtol=0, atol=1e-8):
        raise ValueError("Invalid class scores")
    if not 0.5 < minimum <= 1 or not 0 <= limit < 0.5:
        raise ValueError("Invalid guard thresholds")
    return proposal & (p[:, 0] >= minimum) & (p[:, 2:].sum(1) <= limit)


def design(f, z):
    # Timing, pre-QRS shape, QRS morphology and confirmation evidence.
    return np.column_stack((features(f, z), z[:, :3], z[:, 14:])).astype("float32")


def training_indices(y, rng):
    """Sample only training beats. The original code 4 means Q and 5 means unmatched."""
    ids = []
    for label, size in zip((0, 1, 2, 3, 5), (50000, 15000, 18000, 7500, 15000), strict=True):
        pool = np.flatnonzero(y == label)
        if not len(pool):
            raise ValueError("Missing training class")
        if size <= len(pool):
            ids.append(rng.choice(pool, size, replace=False))
        else:
            ids.append(np.concatenate([pool, rng.choice(pool, size - len(pool))]))
    return rng.permutation(np.concatenate(ids))


def fit(x, y):
    from sklearn.ensemble import HistGradientBoostingClassifier

    ids = training_indices(y, np.random.default_rng(42))
    target = np.where(y[ids] == 5, 4, y[ids])
    model = HistGradientBoostingClassifier(
        max_iter=85,
        max_leaf_nodes=15,
        min_samples_leaf=35,
        l2_regularization=2,
        learning_rate=0.1,
        random_state=42,
        early_stopping=False,
    )
    return model.fit(x[ids], target)
