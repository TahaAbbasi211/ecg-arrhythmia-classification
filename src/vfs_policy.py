"""Frozen V/F verification with two independently seeded masked ECG encoders."""

import numpy as np


def route(multirate, hybrid, fs):
    if not np.isfinite(fs) or fs <= 0 or hybrid.shape != multirate.shape:
        raise ValueError("Invalid source rate or predictions")
    if not np.isin(multirate, range(5)).all() or not np.isin(hybrid, range(5)).all():
        raise ValueError("Invalid predictions")
    eligible = np.isin(hybrid, [2, 3])
    if not np.array_equal(eligible, np.isin(multirate, [2, 3])) or not np.array_equal(
        multirate[~eligible], hybrid[~eligible]
    ):
        raise ValueError("Protected calls disagree")
    return (multirate if fs < 180 else hybrid).copy()


PAIRS = ("full", "replicate", "tri_align", "tri_align73")
CONTROLS = ("tri_full", "tri_replicate", "tri_scratch", "tri_ssl_only", "tri_adversary_only")
MODELS = (*PAIRS, *CONTROLS, "scratch", "ssl_only", "adversary_only")


def flag(scores, fs, rule):
    """Return review masks on previous F calls only. Scores are uncalibrated."""
    top, floor = rule
    if not 0 <= top <= 1 or not 0 <= floor <= 1 or not np.isfinite(fs) or fs <= 0:
        raise ValueError("Invalid cutoff or rate")
    for name in MODELS:
        p = scores[name]
        expected = (len(scores["full"]), 3) if name.startswith("tri_") else (len(scores["full"]),)
        if p.shape != expected or not ((p >= 0) & (p <= 1)).all():
            raise ValueError("Invalid encoder scores")
        if p.ndim == 2 and not np.allclose(p.sum(1), 1):
            raise ValueError("Invalid class probabilities")
    low = np.maximum(scores["full"], scores["replicate"]) <= top
    background = np.minimum(scores["tri_align"][:, 2], scores["tri_align73"][:, 2]) >= floor
    raw = low & background
    masks = dict(
        review=raw,
        binary_only=low,
        background_only=background,
        no_alignment=low
        & (np.minimum(scores["tri_full"][:, 2], scores["tri_replicate"][:, 2]) >= floor),
    )
    for k in ("scratch", "ssl_only", "adversary_only", "full", "replicate"):
        masks[k] = (scores[k] <= top) & (scores["tri_" + k][:, 2] >= floor)
    if fs < 180:
        masks = {k: np.zeros_like(raw) for k in masks}
    masks["all_rates"] = raw
    return masks


def revise(previous, mask):
    ids = np.flatnonzero(previous == 3)
    if mask.dtype != bool or mask.shape != ids.shape:
        raise ValueError("Expected one review flag per F call")
    result = previous.copy()
    result[ids[mask]] = 6
    return result
