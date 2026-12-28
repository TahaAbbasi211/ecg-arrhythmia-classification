"""Inference for an offline S versus competing V-call contrastive encoder."""

import numpy as np
from src.sv_clusters import FIELDS, normalize


def logits(x, model):
    if x.ndim != 2 or x.shape[1] != len(FIELDS) or not np.isfinite(x).all():
        raise ValueError("Invalid candidate features")
    h = np.clip((x - model["center"]) / model["scale"], -5.0, 5.0)
    for params in model["layers"]:
        h = np.tanh(h @ np.asarray(params["weight"]).T + params["bias"])
    return normalize(h) @ np.asarray(model["axis"])


def evidence(x, models):
    scores = np.stack([logits(x, model) for model in models])
    return scores.mean(0) - scores.std(0)


def safeguards(x):
    """Patient-relative coupling, competing morphology and cluster support."""
    f = dict(zip(FIELDS, x.T, strict=True))
    relative = f["coupling"] / np.maximum(f["n_coupling"], 1e-6)
    allowed = (
        (relative < 0.88)
        & (f["pause"] > 0.60)
        & (f["pause"] < 1.45)
        & (f["energy"] > 0.03)
        & (f["v_qrs"] > 0.12)
        & (f["S_joint"] < 0.82 * f["N_joint"])
        & (f["S_joint"] < 1.10)
        & (f["S_pre"] < 0.60)
        & (f["N_aligned"] < 0.70)
        & ((f["mad"] < 0.10) | (f["s_rate"] > 0.05))
    )
    return allowed, relative


def margin(x, raw, adaptive=True):
    f = dict(zip(FIELDS, x.T, strict=True))
    allowed, relative = safeguards(x)
    # Raise the required model margin for diffuse P clusters, weak correspondence
    # to local S timing, and coupling close to the patient's N pattern.
    penalty = (
        0.22 * f["S_width"]
        + 0.16 * np.minimum(f["S_pre"], 1)
        + 0.40 * abs(f["coupling"] - f["s_coupling"])
        + 0.40 * np.maximum(relative - 0.70, 0)
    )
    return np.where(allowed, raw - (penalty if adaptive else 0.0), -np.inf)


def select(adjusted, limit, cap):
    if not np.isfinite(limit) or cap < 1 or np.isnan(adjusted).any():
        raise ValueError("Invalid intervention policy")
    take = np.flatnonzero(adjusted > limit)
    return take[np.argsort(-adjusted[take], kind="stable")[:cap]]


def predict(prior, keep, idx, x, cfg, adaptive=True):
    if (
        prior.ndim != 1
        or keep.dtype != bool
        or keep.shape != prior.shape
        or idx.shape != (len(x),)
        or not np.issubdtype(idx.dtype, np.integer)
        or (np.diff(idx) <= 0).any()
        or np.any(idx < 0)
        or np.any(idx >= len(prior))
        or not keep[idx].all()
        or np.any(prior[idx] != 2)
    ):
        raise ValueError("Expected distinct retained V candidates")
    score = margin(x, evidence(x, cfg["models"]), adaptive)
    out = prior.copy()
    limit = cfg["limit" if adaptive else "fixed_limit"]
    out[idx[select(score, limit, cfg["cap"])]] = 1
    return out, score
