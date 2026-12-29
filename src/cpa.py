"""Cross-patient alignment for one window of residual V decisions."""

import numpy as np
from src.rbf import features, learn, distances


def morphology(x):
    """Use one mean per lead pair, including when inputs are tied."""
    features(x)
    out = x.copy().astype(float)
    for i in (12, 14, 25, 27, 38, 40):
        out[:, i : i + 2] = out[:, i : i + 2].mean(1, keepdims=True)
    return out


COLS = np.array([5, 12, 13, 14, 15, 25, 26, 27, 28, 38, 39, 40, 41, 60, 61, 62])


def robust(x):
    center = np.median(x, axis=0)
    return center, np.maximum(1.4826 * np.median(np.abs(x - center), axis=0), 0.025)


def align(x, model):
    """Shrink local location and spread estimates. Preserve native coupling and pause."""
    out = morphology(x)
    if len(x) < 2:
        return out
    target = np.asarray(model["location"])
    width = np.asarray(model["spread"])
    if (
        target.shape != COLS.shape
        or width.shape != COLS.shape
        or (width <= 0).any()
        or not np.isfinite(target + width).all()
    ):
        raise ValueError("Invalid reference scale")
    block = out[:, COLS]
    loc, scale = robust(block)
    correction = (block - loc) * np.clip(width / scale, 0.5, 2) + target
    out[:, COLS] += len(x) / (len(x) + 32) * np.clip(correction - block, -2 * width, 2 * width)
    return out


def batches(windows):
    groups = {}
    for i, key in enumerate(windows):
        groups.setdefault(key, []).append(i)
    return groups.values()


def aligned(x, windows, model):
    if windows.shape != (len(x),):
        raise ValueError("Invalid windows")
    result = np.empty_like(x, dtype=float)
    for ids in batches(windows):
        result[ids] = align(x[ids], model)
    return result


def train_bank(x, y, u, windows):
    if not len(x):
        raise ValueError("Missing donors")
    loc, width = robust(morphology(x)[:, COLS])
    model = dict(location=loc, spread=width)
    model["aligned"] = learn(aligned(x, windows, model), y, u)
    model["raw"] = learn(morphology(x), y, u)
    return model


def measure(x, u, windows, model):
    d = distances(aligned(x, windows, model), u, model["aligned"])
    raw = distances(morphology(x), u, model["raw"])
    return d, raw


MODES = ("raw", "no_ood", "no_fusion", "full", "strict")
ROUTES = ("hold", "consensus", "repeat", "out_of_distribution", "risk_veto")


def ood_features(d, raw):
    if (
        raw.shape != d.shape
        or d.shape != (len(d), 3)
        or not np.isfinite(d).all()
        or not np.isfinite(raw).all()
        or (d < 0).any()
        or (raw < 0).any()
    ):
        raise ValueError("Invalid prototype distances")
    return np.column_stack([d.min(1), raw.min(1), np.abs(d - raw).max(1)])


def calibrate(d, raw, y):
    positive = y == 1
    if not positive.any() or len(y) != len(d):
        raise ValueError("Missing calibration S")
    bounds = np.quantile(ood_features(d, raw), 0.95, axis=0)
    bounds[2] = np.quantile(np.abs(d - raw).max(1), 0.975)
    return dict(
        bounds=bounds.clip(min=1e-6),
        radius=float(np.quantile(d[positive, 1], 0.90)),
        ratio=float(np.quantile(d[positive, 1] / d[positive][:, [0, 2]].min(1).clip(min=1e-6), 0.90)),
    )


def combine(a, d, raw, cfg):
    from src.ccm import risks
    from scipy.special import expit, logit

    p, q, h, x, b, v, s, m = [
        a[k] for k in ("prob", "previous", "shifted", "x", "bank", "v", "support", "mixture")
    ]
    n = len(p)
    for probs in (p, q, h):
        risks(probs)
    bounds = np.asarray(cfg["bounds"])
    if (
        x.shape != (n, 65)
        or b.shape != (n, 12)
        or v.shape != (n, 8)
        or len(d) != n
        or p.shape != q.shape
        or p.shape != h.shape
        or s.shape != (n,)
        or m.shape != (n,)
        or any(not np.isfinite(r).all() for r in (x, b, v, s, m, bounds))
        or bounds.shape != (3,)
        or (bounds <= 0).any()
        or (v < 0).any()
        or ((s < 0) | (s > 1) | (m < 0) | (m > 1)).any()
        or not all(0 < cfg[k] < np.inf for k in ("radius", "ratio"))
    ):
        raise ValueError("Invalid evidence")
    outlier = (ood_features(d, raw) / bounds).max(1)
    yes, no = v[:, 6:8].T
    # Keep the two sources separate. No reference or patient-specific exception.
    anchor = (
        (b[:, 7] > 0.4)
        & (yes >= 30)
        & (yes > 3 * no)
        & (x[:, 0] < 0.8)
        & (x[:, 1] > 1.15)
        & (q[:, 1] > 0.40)
        & (s > 0.4)
    )
    ordinary = (
        (p[:, 1] > 0.95)
        & (p[:, 2] < 0.02)
        & (q[:, 1] > 0.55)
        & (m > 0.75)
        & (x[:, 0] < 0.8)
        & (x[:, 1] < 1.35)
        & (x[:, 2] < 2.1)
        & (yes >= 5)
        & (s > 0.35)
    )

    def plausible(z):
        relative = z[:, 1] / np.minimum(z[:, 0], z[:, 2]).clip(min=1e-6)
        return (z[:, 1] < cfg["radius"]) & np.where(
            anchor, relative < cfg["ratio"], (z[:, 1] < z[:, 0]) & (z[:, 1] < 1.2 * z[:, 2])
        )

    total = yes + no
    # Reduce reliance on the shifted prior when it diverges from the unshifted one.
    w = 0.5 * np.exp(-4 * np.abs(h[:, 1] - p[:, 1]))
    prior = p + w[:, None] * (h - p)
    rel = s * total / (total + 16)

    def fuse(z):
        contrast = np.log((np.minimum(z[:, 0], z[:, 2]) + 0.05) / (z[:, 1] + 0.05))
        morphology = np.clip(contrast, -0.5, 0.5) * (1 - 0.5 * np.minimum(1, outlier))
        rr = np.log((yes + 1) / (no + 1)) * rel
        # The repeat path has at least 30 S votes and an existing automatic anchor.
        boost = np.where(anchor, np.sqrt(np.minimum(total, 100)), 0.5)
        mass = prior[:, 1:3].sum(1)
        odds = logit(np.divide(prior[:, 1], mass, out=np.zeros(n), where=mass > 0).clip(1e-7, 1 - 1e-7))
        updated = prior.copy()
        updated[:, 1] = mass * expit(odds + morphology + boost * rr)
        updated[:, 2] = mass - updated[:, 1]
        return updated

    # Relax the base S score only for high-count, concordant RR evidence.
    # Require the independent unaligned donors to favour S over both alternatives.
    reinforced = (
        (p[:, 1] > 0.8)
        & (p[:, 2] < 0.02)
        & (q[:, 1] > 0.9)
        & (m > 0.75)
        & (x[:, 0] < 0.8)
        & (x[:, 1] < 1.35)
        & (x[:, 2] < 2.1)
        & (yes >= 60)
        & (yes > 3 * no)
        & (s > 0.5)
        & (raw[:, 1] < np.minimum(raw[:, 0], raw[:, 2]))
    )
    eligible = anchor | ordinary | reinforced

    def select(z):
        probs = np.where(eligible[:, None], fuse(z), prior)
        keep, change = risks(probs)
        return keep, change, probs

    keep, change, probs = select(d)
    raw_keep, raw_change, _ = select(raw)
    limit = 0.20 + 0.15 * np.minimum(1, outlier) + 0.10 * (1 - rel)
    verified = eligible & plausible(d)
    safe = outlier <= 1
    initial = verified & (keep - change > limit)
    auto = initial & safe
    masks = dict(
        raw=eligible & plausible(raw) & safe & (raw_keep - raw_change > limit),
        no_ood=initial,
        no_fusion=verified & safe & (np.subtract(*risks(prior)) > limit),
        full=auto,
        strict=auto & (keep - change > limit + 0.1) & (outlier <= 0.95),
    )
    return masks, dict(
        ood=outlier,
        eligible=eligible,
        verified=verified,
        probabilities=probs,
        anchor=anchor,
        reliability=rel,
        limit=limit,
        keep_cost=keep,
        change_cost=change,
        benefit=keep - change,
        route=np.select([auto & anchor, auto, ~safe, eligible], [2, 1, 3, 4], 0),
    )


def evaluate(a, person, cfg):
    from src.encoder_rank import revise

    if not isinstance(person, str) or not person:
        raise ValueError("Missing patient")
    d, raw = measure(a["x"], np.repeat(person, len(a["idx"])), np.zeros(len(a["idx"]), int), cfg["bank"])
    masks, s = combine(a, d, raw, cfg)
    return {k: revise(a["prior"], a["keep"], a["idx"], mask) for k, mask in masks.items()}, s
