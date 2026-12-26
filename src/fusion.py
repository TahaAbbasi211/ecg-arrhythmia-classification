"""Offline fusion screening using unlabeled, recording-local QRS templates."""

import numpy as np
from scipy.stats import rankdata


def norm(q):
    return np.sqrt(np.mean(q * q, axis=1))


def qrs_features(beats, z):
    """Use one recording or one long-term block, retaining every detected neighbor."""
    beats, z = np.asarray(beats, float), np.asarray(z, float)
    if beats.shape != (len(z), 200) or z.shape != (len(z), 54) or not len(z):
        raise ValueError("Expected nonempty aligned 360 Hz windows and timing evidence")
    if not np.isfinite(beats).all() or not np.isfinite(z).all():
        raise ValueError("Invalid feature values")
    # Normalize offset and gain, preserving relative amplitude separately.
    q = beats[:, 54:126].copy()
    q -= q.mean(1, keepdims=True)
    amplitude = np.ptp(q, axis=1)
    scale = max(np.median(amplitude), 1e-8)
    q /= np.maximum(amplitude[:, None], 0.1 * scale)
    typical = (z[:, 3] > 0.9) & (z[:, 3] < 1.15)
    if typical.sum() < max(5, 0.1 * len(z)):
        typical = np.ones(len(z), bool)
    anchor = np.median(q[typical], axis=0)
    # Orient to the largest deviation of the usual beat for reversed leads.
    sign = -1 if anchor[np.argmax(abs(anchor))] < 0 else 1
    q *= sign
    anchor *= sign
    residual = q - anchor
    distance = norm(residual)
    early = z[:, 3] < 0.85
    if early.sum() < 5:
        early = np.ones(len(z), bool)
    unusual = early & (distance >= np.quantile(distance[early], 0.75))
    contrast = np.median(residual[unusual], axis=0)
    coeff = np.clip(residual @ contrast / max(contrast @ contrast, 1e-6), -2, 3)
    error = norm(residual - coeff[:, None] * contrast)
    other = norm(residual - contrast)
    if unusual.sum() == 2:
        # A two-beat median is their midpoint. Roundoff must not break the
        # exact distance tie when deriving within-record ranks.
        other[unusual] = other[unusual].mean()
    gradient = np.diff(q, axis=1)
    energy = gradient**2
    cumulative = energy.cumsum(1) / np.maximum(energy.sum(1, keepdims=True), 1e-10)
    left = (cumulative < 0.1).sum(1)
    right = (cumulative < 0.9).sum(1)
    values = [
        amplitude / scale,
        distance,
        other,
        coeff,
        error,
        error / (distance + 0.01),
        norm(np.diff(residual, axis=1)),
        q.max(1),
        q.min(1),
        q.argmax(1),
        q.argmin(1),
        gradient.max(1),
        gradient.min(1),
        left,
        right,
        right - left,
        np.abs(gradient).sum(1),
        norm(np.diff(gradient, axis=1)),
    ]
    for a, b in [(0, 24), (24, 48), (48, 72)]:
        values.extend([norm(residual[:, a:b]), norm(gradient[:, a:b]), norm(q[:, a:b])])
    for v in (distance, other, amplitude, right - left, norm(gradient)):
        values.append(rankdata(v) / len(v))
    # Interval and morphology context on either side. No circular padding.
    for offset in (-2, -1, 1, 2):
        j = np.clip(np.arange(len(z)) + offset, 0, len(z) - 1)
        values.extend((distance[j], coeff[j], norm(q - q[j]), z[j, 3]))
    pooled = residual.reshape(len(z), 12, 6).mean(2)
    return np.column_stack((z, *values, pooled)).astype("float32")


def sample(y, patients, rng, hard=None):
    """Return training row indices, upweighting underrepresented positive subjects."""
    positives = np.flatnonzero(y == 3)
    if not len(positives):
        raise ValueError("No fusion beats in training")
    _, ix, count = np.unique(patients[positives], return_inverse=True, return_counts=True)
    w = count[ix] ** -0.5
    draws = rng.choice(positives, 3000, replace=True, p=w / w.sum())
    selected = [positives, draws]
    if hard is not None and (hard.shape != y.shape or not np.isfinite(hard).all()):
        raise ValueError("Missing out-of-fold mining scores")
    for label, budget in [(0, 15000), (1, 1500), (2, 6000), (5, 2000)]:
        pool = np.flatnonzero(y == label)
        n = min(len(pool), budget)
        if hard is not None and len(pool) > n:
            # Replace half the random negatives by the most misleading negatives.
            order = np.argsort(-hard[pool], kind="stable")
            selected.append(pool[order[: n // 2]])
            pool = pool[order[n // 2 :]]
            n -= n // 2
        selected.append(rng.choice(pool, n, replace=False))
    return rng.permutation(np.concatenate(selected))


def fit(x, y, patients, hard=None):
    from sklearn.ensemble import HistGradientBoostingClassifier

    ids = sample(y, patients, np.random.default_rng(42), hard)
    return HistGradientBoostingClassifier(
        max_iter=90,
        max_leaf_nodes=12,
        learning_rate=0.09,
        min_samples_leaf=30,
        l2_regularization=2,
        random_state=42,
        early_stopping=False,
    ).fit(x[ids], y[ids] == 3)
