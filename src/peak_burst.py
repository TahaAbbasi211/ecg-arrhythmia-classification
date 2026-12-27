"""Exploratory support constraint for sustained disagreement in the offline replay."""

import numpy as np


def sustained(peaks, proposed):
    """Require five candidate exclusions within five seconds on either side."""
    peaks = np.asarray(peaks)
    if (
        peaks.ndim != 1
        or peaks.shape != proposed.shape
        or proposed.dtype != bool
        or (np.diff(peaks) <= 0).any()
    ):
        raise ValueError("Invalid proposal timeline")
    candidates = peaks[proposed]
    start = np.searchsorted(candidates, peaks - 1800)
    end = np.searchsorted(candidates, peaks + 1800, side="right")
    return proposed & (end - start >= 5)
