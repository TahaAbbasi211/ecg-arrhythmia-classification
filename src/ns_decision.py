"""Thresholded S to N corrections with a fixed set of peaks and fixed V calls."""

import numpy as np


def revise(labels, removed, score, x, setting):
    labels = np.asarray(labels)
    removed = np.asarray(removed)
    score = np.asarray(score)
    if (
        labels.ndim != 1
        or removed.dtype != bool
        or removed.shape != labels.shape
        or score.shape != labels.shape
    ):
        raise ValueError("Invalid decision inputs")
    if x.shape != (len(labels), 133) or not np.isfinite(x).all():
        raise ValueError("Expected finite adaptive features")
    if not ((score >= 0) & (score <= 1)).all() or not np.isin(labels, [0, 1, 2]).all():
        raise ValueError("Invalid scores or labels")
    cutoff, minimum_rr, minimum_corr = setting
    if not 0 < cutoff < 1 or not 0 <= minimum_rr <= 1 or not -1 <= minimum_corr <= 1:
        raise ValueError("Invalid operating point")
    eligible = (labels == 1) & ~removed & (score <= cutoff)
    # First timing feature is previous RR / local median. QRS correlation is shape feature 17.
    eligible &= (x[:, 0] >= minimum_rr) & (x[:, 91 + 17] >= minimum_corr)
    out = labels.copy()
    out[eligible] = 0
    return out


def combine(probabilities):
    short, long, adaptive = (probabilities[key] for key in ("short", "long", "adaptive"))
    return dict(**probabilities, consensus=np.maximum.reduce([short, long, adaptive]))


def regular_score(consensus, x):
    """Secondary control for a sustained stable rhythm, using the same three scores."""
    # Columns 58 and 70 are the RR coefficients of variation over one and five minutes.
    stable = (x[:, 58] <= 0.1) & (x[:, 70] <= 0.15)
    stable &= (np.abs(x[:, 0] - 1) <= 0.1) & (np.abs(x[:, 1] - 1) <= 0.1)
    return np.where(stable, consensus, 1.0)
