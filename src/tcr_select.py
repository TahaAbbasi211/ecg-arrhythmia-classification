"""Secondary SVDB hypothesis from development errors, separate from the pooled rule."""

import numpy as np


def recurrent(a, h, q, svdb):
    x, v = a["x"], a["votes"]
    early = (x[:, 0] < 0.7) & (x[:, 1] > 1.25)
    prevalence = (x[:, 63] > 0.05) & (x[:, 64] < 0.08)
    bilateral = np.minimum(v[:, 1], v[:, 4]) > 0.45
    corroborated = ((x[:, 58] > 0.55) & (x[:, 36] > 0.5)) | ((v[:, 6] >= 10) & (h[:, 1] > 0.55))
    return (
        svdb
        & early
        & prevalence
        & bilateral
        & corroborated
        & (h[:, 4] > 0.6)
        & (a["prob"] > 0.15)
        & (q > 0.60)
    )
