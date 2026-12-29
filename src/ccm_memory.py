"""Within-record memory over existing two-lead morphology descriptors."""

import numpy as np
from scipy.spatial.distance import cdist
from src.sme_policy import evaluate

MEMORY_SIZE = 12


def memory(x, soft, accepted):
    """Retrieve at most 12 other beats per query. Store only signal-derived values."""
    n = len(x)
    if (
        x.shape != (n, 65)
        or soft.shape != (n,)
        or accepted.shape != (n,)
        or accepted.dtype != bool
        or not np.isfinite(x).all()
        or not np.isfinite(soft).all()
        or ((soft < 0) | (soft > 1)).any()
    ):
        raise ValueError("Invalid patient memory")
    result = np.zeros((n, MEMORY_SIZE))
    if n < 2:
        return result

    # Relative amplitudes, slopes, and distances to N/S/V waveforms.
    def region(start):
        z = x[:, start : start + 10]
        scale = np.array([0.35, 0.35, 0.08, 0.08, 0.24, 0.24, 0.24, 0.24, 0.24, 0.24])
        return np.clip(z / scale, -8, 8) / np.sqrt(10)

    qrs = region(25)
    shape = np.column_stack([qrs, 0.5 * region(12), 0.5 * region(38), x[:, :2] / 0.25])
    # Include previous automatic S decisions as provisional anchors only.
    votes = np.where(accepted, 1.0, soft)
    for lo in range(0, n, 96):
        ids = np.arange(lo, min(lo + 96, n))
        dist = cdist(shape[ids], shape, "sqeuclidean")
        dist[np.arange(len(ids)), ids] = np.inf
        k = min(n - 1, 12)
        top = np.argpartition(dist, k - 1, axis=1)[:, :k]
        d = np.take_along_axis(dist, top, axis=1)
        w = np.exp(-d / 1.5)
        strength = w.sum(1)
        norm = w / (strength[:, None] + 0.25)
        s = votes[top]
        near_v = x[top, 37]
        local = (norm * s).sum(1)
        anchor = accepted[top]
        result[ids] = np.column_stack(
            [
                local,
                (norm * near_v).sum(1),
                strength / k,
                (norm * anchor).sum(1),
                np.exp(-d.min(1) / 1.5),
                np.max(w * s, axis=1),
                np.sum(norm * (s - local[:, None]) ** 2, axis=1),
                np.max(w * anchor, axis=1),
                (norm * x[top, 36]).sum(1),
                (norm * x[top, 58]).sum(1),
                (norm * x[top, 35]).sum(1),
                np.sum(w * anchor, axis=1),
            ]
        )
    return result


def residual(a, person, cfg):
    policies, s = evaluate(a, person, cfg)
    prior = policies["full"]
    accepted = prior[a["idx"]] == 1
    take = ~accepted
    bank = memory(a["x"], s["mixture"], accepted)
    return dict(
        prior=prior,
        idx=a["idx"][take],
        bank=bank[take],
        **{
            k: a[k][take]
            for k in ("x", "v", "encoder", "support", "p0", "flat", "bayes", "sd", "mixed", "route")
        },
        **{k: s[k][take] for k in ("morphology", "rhythm", "fusion", "mixture", "pooled", "spread")},
    )
