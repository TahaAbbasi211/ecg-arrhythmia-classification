"""Label-free rescue and bounded review ordering for a single patient's timeline."""

import numpy as np

MODES = ("full", "replicate", "exclude208", "single", "no_proto", "ce")
NAMES = ("consensus", "paired", *MODES)
BUDGET = 5


def scores(s):
    if s.ndim != 2 or s.shape[1] != len(MODES) or not ((s >= 0) & (s <= 1)).all():
        raise ValueError("Invalid F scores")
    return np.column_stack([s[:, :3].min(1), s[:, :2].mean(1), s])


def eligible(z, confidence, rule):
    threshold, lo, hi, residual = rule
    return (confidence >= threshold) & (z[:, 3] >= lo) & (z[:, 3] <= hi) & (z[:, 4] <= residual)


def choose(base, s, z, cfg):
    if (
        z.shape != (len(base), 10)
        or not np.isfinite(z).all()
        or len(s) != len(base)
        or not np.isin(base, [0, 1, 2, 3, 4, 6]).all()
    ):
        raise ValueError("Invalid parent")
    all_scores = scores(s)
    candidates = np.isin(base, [0, 2, 4, 6])
    result = {}
    for name, confidence in zip(NAMES, all_scores.T, strict=True):
        ids = np.flatnonzero(candidates)
        order = ids[np.argsort(-confidence[ids], kind="stable")]
        result[name] = order[:BUDGET]
    order = np.flatnonzero(candidates)
    order = order[np.argsort(-all_scores[order, 0], kind="stable")]
    deferred = order[base[order] == 6]
    result["review_first"] = np.r_[deferred, order[base[order] != 6]][:BUDGET]
    reserve = np.r_[deferred[:2], order[base[order] == 2][:1]]
    result["mixed"] = np.r_[reserve, order[~np.isin(order, reserve)]][:BUDGET]
    result["confidence_only"] = order[all_scores[order, 0] >= 0.90][: cfg["cap"]]
    result["chronological"] = np.flatnonzero(base == 6)[:BUDGET]
    auto = np.flatnonzero(candidates & eligible(z, all_scores[:, 0], cfg["rule"]))
    result["automatic"] = auto[np.argsort(-all_scores[auto, 0], kind="stable")[: cfg["cap"]]]
    return result


def backlog(queues, model="full"):
    """Post hoc comparison. Preserve earlier referrals in time order, then fill open slots."""
    ordered = dict.fromkeys([*queues["chronological"], *queues[model]])
    return np.array(list(ordered)[:BUDGET], dtype=int)


def confirmed(peaks, queue, verified):
    """Restrict manual F corrections to unique peaks from this recording's queue."""
    allowed = {int(peaks[i]): int(i) for i in queue}
    if len(allowed) != len(queue):
        raise ValueError("Ambiguous peak")
    changes = set()
    for peak, label in verified:
        if peak not in allowed or label not in set("NSVFQX"):
            raise ValueError("Expected distinct queried peaks and NSVFQX labels")
        i = allowed.pop(peak)
        if label == "F":
            changes.add(i)
    return changes
