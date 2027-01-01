"""Patient-level empirical Bayes calibration for thresholds on residual S calls."""

import numpy as np
from scipy.special import betaincinv

CUTS = np.arange(-1.0, 3.01, 0.25)


def maxima(scores, owners, n):
    out = np.full((n, scores.shape[1]), -np.inf)
    np.maximum.at(out, owners, scores)
    return out


def statistics(raw, eligible, confirmed, patients):
    keys, owner = np.unique(patients, return_inverse=True)
    mask = eligible & ~confirmed
    peak = maxima(raw[eligible], owner[eligible], len(keys))
    control = maxima(raw[mask], owner[mask], len(keys))
    support = peak[:, :, None] > CUTS
    failure = control[:, :, None] > CUTS
    # One Bernoulli result per patient and cutoff, including a pooled parent.
    trials = np.concatenate([support.any(1, keepdims=True), support], axis=1)
    errors = np.concatenate([failure.any(1, keepdims=True), failure], axis=1)
    return keys, control, trials, errors


def calibrate(control, trials, errors, floors):
    # Beta(1,1) global prior. Shrink sparse subgroups toward the pooled patient risk.
    parent = (errors[0] + 1) / (trials[0] + 2)
    a = errors[1:] + 3 * parent
    b = trials[1:] - errors[1:] + 3 * (1 - parent)
    upper = betaincinv(a, b, 0.90)
    # Controls contribute at most one value per patient. Discard the most extreme
    # two and take a high quantile of the remaining patient maxima.
    tail = []
    for col in control.T:
        v = np.sort(col[np.isfinite(col)])
        if len(v) < 30:
            raise ValueError("Insufficient independent controls")
        tail.append(np.quantile(v[:-2], 0.99))
    thresholds = np.asarray(floors) + 0.2 * np.tanh(tail)
    return dict(
        thresholds=thresholds, upper=upper, mean=a / (a + b), trials=trials, errors=errors, tail=tail
    )


def apply(raw, eligible, cfg):
    upper = np.asarray(cfg["upper"])
    limits = np.asarray(cfg["thresholds"])
    if (
        limits.shape != (raw.shape[1],)
        or upper.shape != (len(limits), len(CUTS))
        or not np.isfinite(limits).all()
        or not np.isfinite(upper).all()
        or ((upper < 0) | (upper > 1)).any()
    ):
        raise ValueError("Invalid calibration")
    idx = np.searchsorted(CUTS, raw, side="left").clip(1, len(CUTS)) - 1
    risk = np.take_along_axis(upper.T, idx, axis=0)
    margin = raw - limits - 0.45 * risk
    group = margin.argmax(1)
    i = np.arange(len(raw)), group
    return dict(
        eligible=eligible,
        group=group,
        score=raw[i],
        risk=risk[i],
        margin=margin[i],
        active=eligible & (margin[i] > 0),
    )
