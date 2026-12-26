"""Temporal confidence scores for original F calls, using only earlier patient templates."""

import numpy as np
from scipy.special import expit
from src.active_review import waveform, ENCODERS
from src.shot_policy import unit

TARGETS = (0, 2, 3)
CONFIRM = (0.85, 0.30, 0.0, 0.75)
CAP = 3


def evidence(x, z, p, valid, scores, begin, exclude=(), static=False):
    """Update class prototypes from the last 16 trusted calls in a 256-event history."""
    n = len(p)
    if x.shape != (n, 278) or scores.shape != (n, 2) or valid.shape != (n,) or not 0 <= begin <= n:
        raise ValueError("Invalid timeline")
    if not np.isfinite(x).all() or not ((scores >= 0) & (scores <= 1)).all() or valid.dtype != bool:
        raise ValueError("Invalid model inputs")
    if any(z[k].shape != (n, 32) or not np.isfinite(z[k]).all() for k in ENCODERS):
        raise ValueError("Invalid embeddings")
    eligible = valid & (p == 3) & (np.arange(n) >= begin)
    eligible[list(exclude)] = False
    ids = np.flatnonzero(eligible)
    rr = x[:, 3].clip(0.2, 3)
    current = np.column_stack([scores[ids], rr[ids], x[ids, 55], x[ids, 103]])
    context = []
    for span in (12, 96):
        prev = np.maximum(0, ids - span)
        for series in (rr, rr**2, p == 0, p == 2, p == 3):
            prefix = np.r_[0, np.cumsum(series, dtype=float)]
            context.append((prefix[ids] - prefix[prev]) / np.maximum(1, ids - prev))
    context = np.column_stack(context)
    proto = np.zeros((len(ids), 3, 5))
    for j, c in enumerate(TARGETS):
        trusted = scores.min(1) >= 0.5 if c == 3 else scores.max(1) <= 0.35
        anchors = np.flatnonzero((p == c) & valid & trusted)
        for i, t in enumerate(ids):
            end = n // 5 if static else t
            end = min(t, end)
            high = np.searchsorted(anchors, end)
            support = anchors[max(0, high - 16) : high]
            support = support[support >= end - 256]
            if not len(support):
                continue
            # Exponential forgetting by distance in detector events.
            w = np.exp((support - end) / 64)
            wave = waveform(x[np.r_[t, support]])
            center = unit(np.average(wave[1:], axis=0, weights=w))
            shape = float((wave[0] * center).sum(1).min())
            cos = [float(z[k][t] @ unit(np.average(z[k][support], axis=0, weights=w))) for k in ENCODERS]
            proto[i, j] = [
                min(cos),
                np.mean(cos),
                shape,
                len(support) / 16,
                np.exp((support[-1] - end) / 64),
            ]
    return dict(ids=ids, local=current, context=context, proto=proto)


def design(ev, mode):
    blocks = [ev["local"]]
    if mode != "no_context":
        blocks.append(ev["context"])
    if mode != "no_proto":
        blocks.append(ev["proto"].reshape(-1, 15))
    return np.column_stack(blocks)


def predict(model, x, calibrated=True):
    a = ((x - model["mean"]) / model["scale"]).clip(-5, 5)
    logits = a @ np.array(model["weights"]).T + model["bias"]
    if calibrated:
        logits = logits * model["slopes"] + model["offsets"]
    return expit(logits)


def verified(x, z, valid, ids, path, begin):
    """Compare each candidate to the closest reviewed waveform in each target class."""
    if any(i < 0 or i + 3 >= begin or not valid[i] for i, *_ in path):
        raise ValueError("Invalid patient support")
    out = np.full((len(ids), 2, 3), -2.0)
    if not len(ids) or not path:
        return out
    examples = np.array([i for i, *_ in path])
    labels = np.array([r[1] for r in path])
    matches = np.einsum("ild,jld->ijl", waveform(x[ids]), waveform(x[examples])).min(2)
    for j, c in enumerate(TARGETS[:2]):
        mask = labels == c
        if not mask.any():
            continue
        closest = examples[mask][matches[:, mask].argmax(1)]
        shape = matches[:, mask].max(1)
        out[:, j, 0] = shape
        out[:, j, 1] = np.minimum.reduce([(z[k][ids] * z[k][closest]).sum(1) for k in ENCODERS])
        out[:, j, 2] = shape - matches[:, ~mask].max(1, initial=-1.0)
    return out


def select(ev, probs, rule, cap=10, guard=None):
    """Only original F can move. Require agreement with both lead shapes and all encoders."""
    confidence, ceiling, shape, cosine, margin = rule
    if probs.shape != (len(ev["ids"]), 3) or not ((probs >= 0) & (probs <= 1)).all() or cap < 1:
        raise ValueError("Invalid posterior")
    group = probs[:, :2].argmax(1)
    j = np.arange(len(group))
    proto = ev["proto"]
    win = proto[j, group]
    rival = proto[j, 1 - group]
    gap = win[:, 2] - rival[:, 2]
    strength = probs[j, group]
    keep = (
        (strength >= confidence)
        & (probs[:, 2] <= ceiling)
        & (win[:, 2] >= shape)
        & (win[:, 0] >= cosine)
        & (win[:, 3] >= 3 / 16)
        & (gap >= margin)
    )
    if guard is not None:
        shape_min, cos_min, delta, rank_max = guard
        match = ev["verified"][j, group]
        keep &= (match[:, 0] >= shape_min) & (match[:, 1] >= cos_min) & (match[:, 2] >= delta)
        keep &= ev["local"][:, :2].max(1) <= rank_max
    q = np.flatnonzero(keep)
    chosen = q[np.argsort(-strength[q], kind="stable")[:cap]]
    return {int(ev["ids"][i]): TARGETS[group[i]] for i in chosen}


def fusion_risk(raw, calibrated):
    """Keep class ranking on the native scale. Use calibrated F risk as an additional veto."""
    out = raw.copy()
    out[:, 2] = np.maximum(raw[:, 2], calibrated[:, 2])
    return out


def refine(x, z, p, valid, scores, begin, prior_changes, path, cfg):
    """Keep earlier review decisions and return temporally corroborated changes."""
    ev = evidence(x, z, p, valid, scores, begin, prior_changes)
    ev["verified"] = verified(x, z, valid, ev["ids"], path, begin)
    matrix = design(ev, "full")
    probs = fusion_risk(
        predict(cfg["models"]["full"], matrix, False), predict(cfg["models"]["full"], matrix)
    )
    updates = select(ev, probs, cfg["rule"], CAP, CONFIRM)
    return {i: "NSV"[c] for i, c in updates.items()}
