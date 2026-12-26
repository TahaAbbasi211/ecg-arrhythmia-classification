"""Offline local confirmation of suspected F beats among prior N calls."""

import numpy as np
from scipy.spatial import cKDTree

NAMES = ("full", "replicate", "uniform", "single", "unit")


def margins(features, previous, score):
    """Compare three neighbors of each type in one recording. Queries and support never intersect."""
    if features.shape != (len(previous), 114) or score.shape != previous.shape:
        raise ValueError("Invalid feature alignment")
    normal = previous == 0
    query = normal & (score >= 0.1)
    result = np.full(len(previous), -1.0)
    groups = (normal & (score < 0.01), previous == 3)
    if not query.any() or min(m.sum() for m in groups) < 3:
        return result
    x = features[:, :102].astype(float)
    x = (x - x.mean(0)) / x.std(0).clip(0.01)
    dn, df = [cKDTree(x[m]).query(x[query], k=3)[0].mean(1) for m in groups]
    result[query] = (dn - df) / np.maximum(dn + df, 1e-8)
    return result


def signals(features, previous, pred):
    if not np.isin(previous, [0, 1, 2, 3, 4, 6]).all() or not np.isfinite(features).all():
        raise ValueError("Invalid previous decisions or inputs")
    values = {}
    for name in NAMES:
        p = pred[name]
        if p.shape != (len(previous), 2) or not ((p >= 0) & (p <= 1)).all():
            raise ValueError("Invalid scores")
        values[name] = p[:, 0] if name == "single" else np.minimum(p[:, 0], p[:, 1])
    values["consensus"] = np.minimum(values["full"], values["replicate"])
    result = dict(residual=features[:, 55], normal=previous == 0)
    for name, p in values.items():
        result[name] = p
        result[name + "_margin"] = margins(features, previous, p)
    return result


def variants(data, fs, rule):
    threshold, margin, residual = rule
    if (
        not 0.1 <= threshold <= 1
        or not 0 <= margin <= 1
        or not 0 <= residual <= 1
        or not np.isfinite(fs)
        or fs <= 0
    ):
        raise ValueError("Invalid operating point")
    eligible = data["normal"]
    unusual = data["residual"] >= residual

    def change(name):
        return eligible & (data[name] >= threshold) & (data[name + "_margin"] >= margin) & unusual

    out = {name: change(name) for name in NAMES}
    out["recovery"] = change("consensus")
    out["no_neighbors"] = eligible & (data["consensus"] >= threshold) & unusual
    out["no_residual"] = (
        eligible & (data["consensus"] >= threshold) & (data["consensus_margin"] >= margin)
    )
    out["loose"] = eligible & (data["consensus"] >= 0.1) & (data["consensus_margin"] >= 0.1) & unusual
    out["strict"] = out["recovery"] & (data["consensus"] >= 0.75) & (data["consensus_margin"] >= 0.3)
    raw = out["recovery"]
    if fs < 180:
        out = {name: np.zeros_like(raw) for name in out}
    out["all_rates"] = raw
    return out


def revise(previous, change):
    if change.shape != previous.shape or change.dtype != bool or (previous[change] != 0).any():
        raise ValueError("Only N predictions can change")
    return np.where(change, 3, previous)


def combine(previous, masks):
    """Exploratory fallback to strict when prior F and V support are sparse."""
    dense = (np.mean(previous == 3) >= 0.01) and (np.mean(previous == 2) >= 0.05)
    strict = masks["strict"]
    single = masks["single"]
    multi = masks["loose"]
    return dict(
        combined=strict | (dense & (single | masks["recovery"])),
        corroborated=strict | (dense & single & multi),
        union=single | masks["recovery"],
    )
