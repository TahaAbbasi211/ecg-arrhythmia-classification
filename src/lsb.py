"""Offline label-prior adaptation on one residual V grid. No reference labels."""

import numpy as np
from src.ccm import risks
from src.encoder_rank import revise

MODES = ("static", "shift", "unguarded", "full", "strict")
ROUTES = ("hold", "automatic", "conflict", "prototype_veto")


def normalize(a):
    return a / a.sum(1, keepdims=True)


def shift(p, source, strength):
    """Three disjoint folds of a recording. Shrink EM prevalence toward the source."""
    risks(p)
    source = np.asarray(source, float)
    if (
        source.shape != (6,)
        or not np.isfinite(source).all()
        or not (source > 0).all()
        or not np.isclose(source.sum(), 1)
        or not np.isfinite(strength)
        or strength <= 0
    ):
        raise ValueError("Invalid source prior")
    out = p.astype(float).copy()
    folds = np.arange(len(p)) % 3
    for fold in range(min(3, len(p))):
        train = p[folds != fold]
        if not len(train):
            continue
        weight = min(1.0, 128 / len(train))
        ratio = np.ones(6)
        for _ in range(20):
            counts = normalize(train * ratio).sum(0) * weight
            mean = (strength * source + counts) / (strength + counts.sum())
            ratio = np.clip(mean / source, 0.25, 4.0)
        out[folds == fold] = normalize(p[folds == fold] * ratio)
    return out


def update(p, v, strength):
    """Beta mean of S vs V under discounted patient-specific RR pseudo-counts."""
    risks(p)
    if (
        v.shape != (len(p), 8)
        or not np.isfinite(v).all()
        or (v < 0).any()
        or not np.isfinite(strength)
        or strength <= 0
    ):
        raise ValueError("Invalid timing evidence")
    counts = v[:, 6:]
    total = counts.sum(1, keepdims=True)
    evidence = counts * np.minimum(1, 12 / np.maximum(total, 1))
    out = p.astype(float).copy()
    mass = p[:, 1:3].sum(1, keepdims=True)
    out[:, 1:3] = (strength * p[:, 1:3] + mass * evidence) / (strength + evidence.sum(1, keepdims=True))
    return out


def verify(x):
    """Mean distance to the closest three predicted N/S/V prototypes per view."""
    if x.shape != (len(x), 65) or not np.isfinite(x).all():
        raise ValueError("Invalid morphology")
    d = np.stack([x[:, i : i + 6 : 2] for i in (17, 30, 43, 52)], axis=1)
    if (d < 0).any():
        raise ValueError("Invalid distance")
    margin = np.log((np.minimum(d[:, :, 0], d[:, :, 2]) + 0.025) / (d[:, :, 1] + 0.025))
    # Worst median after dropping any one view.
    return np.sort(margin, axis=1)[:, 1]


def evaluate(a, cfg):
    prior = a["prob"]
    adapted = shift(prior, cfg["source"], cfg["strength"])
    p = update(adapted, a["v"], cfg["beta"])
    margin = verify(a["x"])
    keep, change = risks(p)
    benefit = keep - change
    limit = cfg["limit"]
    if not np.isfinite(limit) or not 0 <= limit <= 1:
        raise ValueError("Invalid threshold")
    bank = a["bank"]
    if bank.shape != (len(p), 12) or not np.isfinite(bank).all() or margin.shape != (len(p),):
        raise ValueError("Invalid patient memory")
    check = (
        (margin > 0)
        & (a["x"][:, 0] < 0.8)
        & (a["x"][:, 2] < 2)
        & (bank[:, 2] > 0.2)
        & (bank[:, 7] >= 0.25)
    )
    accept = (benefit > limit) & check

    def select(mask):
        return revise(a["prior"], a["keep"], a["idx"], mask)

    policies = dict(
        static=select((np.subtract(*risks(prior)) > limit) & check),
        shift=select((np.subtract(*risks(adapted)) > limit) & check),
        unguarded=select(benefit > limit),
        full=select(accept),
        strict=select(accept & (margin > 0.1) & (benefit > limit + 0.05)),
    )
    return policies, dict(
        probabilities=p,
        adapted=adapted,
        margin=margin,
        keep_cost=keep,
        change_cost=change,
        benefit=benefit,
        route=np.select([accept, a["conflict"], benefit > limit], [1, 2, 3], 0),
    )
