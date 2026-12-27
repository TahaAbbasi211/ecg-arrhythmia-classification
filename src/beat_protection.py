"""Additional rhythm constraints fixed before the 150–180 minute AF evaluation."""

import numpy as np
from src.beat_reclassification import FIELDS, reclassify
from src.peak_validation import NAMES


def protected(base, keep, x, z, limits):
    if x.shape != (len(base), len(NAMES)) or not np.isfinite(x).all():
        raise ValueError("Invalid rhythm evidence")
    candidate = reclassify(base, keep, z, limits)
    f = dict(zip(FIELDS, z.T, strict=True))
    # A short preceding interval can be normal in a sustained regular rhythm.
    # Require local stability before accepting that explanation at a high rate.
    stable = (f["rr_mad"] <= 0.05) & (f["normal_votes"] >= 5)
    normal = (
        (f["prev"] >= 0.8)
        & (f["next"] <= 1.30)
        & (f["normal_fraction"] >= 0.5)
        & ((x[:, NAMES.index("before")] >= 162) | stable)
    )
    # A long pause requires stronger evidence for supraventricular origin.
    early = (f["s_votes"] >= 2) & ((f["next"] <= 1.30) | (f["s_votes"] >= 3))
    accept = ((candidate == 0) & normal) | ((candidate == 1) & early)
    return np.where(accept, candidate, base)
