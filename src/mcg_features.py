"""Leave-query-out QRS prototype learning on a single residual S timeline."""

import numpy as np
from src.arr import unit

EXTRA = "neighbors agreement consistency prototype typical dispersion span".split()


def consensus(d):
    n = len(d["l"])
    values = np.zeros((n, len(EXTRA)))
    if d["shape"].shape != (n, 32):
        raise ValueError("Invalid morphology descriptors")
    shape = unit(d["shape"][:, :16])
    usable = (
        d["safe"]
        & (d["snr"] > 3)
        & (d["band1"] > 3)
        & (d["jitter"] < 0.07)
        & (d["l"] > 0.38)
        & (d["l"] < 0.9)
        & (d["r"] > 1.05)
        & (d["r"] < 1.65)
        & (abs(d["l"] + d["r"] - 2) < 0.22)
        & (d["consensus"] > 0.85)
    )
    # A peer must agree on both coupling time and QRS orientation.
    for i in np.flatnonzero(usable):
        match = (
            usable
            & (abs(d["l"] - d["l"][i]) < 0.09)
            & (abs(d["r"] - d["r"][i]) < 0.13)
            & (abs(d["relative"] - d["relative"][i]) < 0.35 * d["relative"][i])
        )
        match[i] = False
        ids = np.flatnonzero(match)
        if len(ids) < 2:
            continue
        similar = ids[(shape[ids] @ shape[i]) > 0.90]
        if len(similar) < 2:
            continue
        # Learn a robust center and reject outlying members before refitting.
        center = unit(np.median(shape[similar], axis=0))
        fit = shape[similar] @ center
        keep = similar[fit >= max(0.92, np.median(fit) - 0.04)]
        if len(keep) < 2:
            continue
        proto = unit(np.median(shape[keep], axis=0))
        amp = d["relative"][keep]
        center_amp = np.median(amp)
        values[i] = [
            len(keep),
            len(keep) / len(ids),
            np.median(shape[keep] @ proto),
            shape[i] @ proto,
            center_amp,
            np.median(abs(amp - center_amp)),
            np.ptp(d["peaks"][keep]) / 360,
        ]
    return dict(zip(EXTRA, values.T, strict=True))
