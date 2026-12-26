"""Apply a frozen F recovery rule only to quality-screened N predictions."""

import numpy as np
from src.mlf_policy import limit

NAMES = ("full", "replicate", "unclustered", "erm", "original", "exclude", "exclude73", "exclude_plain")


def decisions(prior, valid, low, residual, scores, rule, fs, groups=None):
    if (
        not np.isfinite(fs)
        or fs <= 0
        or prior.ndim != 1
        or valid.dtype != bool
        or not np.isin(prior, [0, 1, 2, 3, 4, 6]).all()
    ):
        raise ValueError("Invalid input decisions")
    if set(scores) != set(NAMES):
        raise ValueError("Incomplete scores")
    for v in (valid, low, residual, *scores.values()):
        if v.shape != prior.shape or not np.isfinite(v).all():
            raise ValueError("Invalid alignment")
    for v in (low, *scores.values()):
        if not ((0 <= v) & (v <= 1)).all():
            raise ValueError("Invalid score")
    support, strong, plain, old, distance = rule
    if not 0 <= support <= strong <= 1 or not all(0 <= v <= 1 for v in (plain, old, distance)):
        raise ValueError("Invalid thresholds")
    eligible = (prior == 0) & valid & (fs >= 180)
    quality = eligible & (low >= old) & (residual >= distance)
    regular = np.minimum(scores["full"], scores["replicate"])
    omitted = np.minimum(scores["exclude"], scores["exclude73"])
    worst = np.minimum(regular, omitted)
    best = np.maximum(regular, omitted)
    ungated = (worst >= support) & (best >= strong) & (scores["unclustered"] >= plain)
    mask = quality & ungated
    out = dict(
        robust=limit(mask, worst, groups),
        uncapped=mask,
        no_exclusion=limit(
            quality & (regular >= strong) & (scores["unclustered"] >= plain), regular, groups
        ),
        without_208=limit(
            quality & (omitted >= strong) & (scores["exclude_plain"] >= plain), omitted, groups
        ),
        no_parent=limit(eligible & (residual >= distance) & ungated, worst, groups),
        loose=limit(eligible & (worst >= support), worst, groups),
        ranking_only=limit(eligible, worst, groups),
    )
    for k in ("full", "erm", "original", "unclustered"):
        out[k] = limit(quality & (scores[k] >= strong), scores[k], groups)
    return out, worst


def supported(prior, features, score, masks):
    """Exploratory local support controls after the primary replay."""
    from src.frec_policy import margins

    if features.shape != (len(prior), 278):
        raise ValueError("Invalid feature layout")
    dense = len(prior) > 0 and (prior == 3).mean() >= 0.01 and (prior == 2).mean() >= 0.05
    # The existing distance routine uses only the first 102 primary features.
    margin = margins(features[:, :114], prior, score)
    local = margin >= 0.20
    base = masks["robust"]
    candidates = base | masks["without_208"] | masks["unclustered"]
    return dict(
        dense=dense & base,
        local=local & base,
        confirmed=(dense | local) & base,
        strict=dense & local & base,
        corroborated=limit(candidates & local, score),
        dense_union=limit(candidates & dense, score),
        dense_loose=limit((candidates | masks["loose"]) & dense, score),
        dual_support=limit(candidates & (dense | local), score),
    )


def neighbors(prior, features, valid, score, queries):
    """Use one common F neighbor across leads and compare against confident N neighbors."""
    out = np.zeros(len(prior), bool)
    ids = np.flatnonzero(queries & valid & (prior == 0))
    normal = valid & (prior == 0) & (score < 0.01)
    fusion = valid & (prior == 3)
    if not len(ids) or not normal.any() or not fusion.any():
        return out
    # The first half of each lead contains the oriented, normalized QRS waveform.
    shape = features[:, 150:].reshape(-1, 2, 64)[:, :, :32].astype(float)
    shape /= np.maximum(np.linalg.norm(shape, axis=-1, keepdims=True), 1e-8)

    def closest(mask):
        sim = np.einsum("qld,nld->qnl", shape[ids], shape[mask])
        return sim.min(2).max(1)

    f = closest(fusion)
    out[ids] = (f >= 0.95) & (f > closest(normal))
    return out


def morphology(prior, features, valid, score, masks):
    base = supported(prior, features, score, masks)["dual_support"]
    broad = (
        masks["robust"]
        | masks["without_208"]
        | masks["unclustered"]
        | masks["loose"]
        | masks["ranking_only"]
    )
    close = neighbors(prior, features, valid, score, broad)

    # Reserve the original decisions before allocating remaining review capacity.
    def extend(candidates):
        return limit(base | candidates, score + 2 * base)

    v = (prior == 2).mean() if len(prior) else 0
    return dict(
        paired_shape=extend(close & (score >= 0.9)),
        nearest=extend(close),
        shape_only=limit(close, score),
        ventricular=extend(masks["robust"] & (v >= 0.10)),
        ventricular_shape=extend(close & (v >= 0.05)),
    )
