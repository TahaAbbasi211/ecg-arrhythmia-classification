"""Cross-patient ECG prototypes and reliability-weighted odds on residual V calls."""

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import expit, logit
from src.ccm import risks
from src.encoder_rank import revise
from src.lsb import evaluate as previous

MODES = ("static", "no_donors", "no_repeat", "full", "strict")
ROUTES = ("hold", "consensus", "anchored", "risk_veto")


def features(x):
    """No neighbouring predictions, model outputs or references enter the encoder."""
    if x.shape != (len(x), 65) or not np.isfinite(x).all():
        raise ValueError("Invalid descriptors")
    return np.column_stack([x[:, :6], x[:, 12:16], x[:, 25:29], x[:, 38:42], x[:, 60:63]])


def centers(z):
    """Deterministic k-medians with at most three centres per patient and class."""
    seeds = [np.median(z, axis=0)]
    while len(seeds) < min(3, 1 + len(z) // 10):
        distance = cdist(z, seeds, "cityblock").min(1)
        seeds.append(z[np.argmax(distance)])
    points = np.array(seeds)
    for _ in range(8):
        assignment = cdist(z, points, "cityblock").argmin(1)
        points = np.stack([np.median(z[assignment == j], axis=0) for j in np.unique(assignment)])
    return points


def learn(x, y, u):
    a = features(x)
    if y.shape != u.shape or y.shape != (len(a),) or not len(a) or not np.isin(y, np.arange(6)).all():
        raise ValueError("Invalid donors")
    center = np.median(a, axis=0)
    scale = np.maximum(np.median(np.abs(a - center), axis=0) * 1.4826, 0.025)
    z = np.clip((a - center) / scale, -5, 5)
    banks = []
    for c in range(3):
        bank = {str(k): centers(z[(u == k) & (y == c)]) for k in np.unique(u[y == c])}
        if len(bank) < 4:
            raise ValueError("Insufficient independent donors")
        banks.append(bank)
    return dict(center=center, scale=scale, banks=banks)


def distances(x, u, model):
    """Median of the three closest distinct donors, excluding the entire query patient."""
    z = np.clip((features(x) - model["center"]) / model["scale"], -5, 5)
    if not np.isfinite(z).all() or u.shape != (len(z),):
        raise ValueError("Invalid patient grid")
    out = np.empty((len(z), 3))
    for c, bank in enumerate(model["banks"]):
        keys = list(bank)
        if len(keys) < 4:
            raise ValueError("Insufficient independent donors")
        arrays = [bank[k] for k in keys]
        start = np.cumsum([0] + [len(a) for a in arrays[:-1]])
        points = np.vstack(arrays)
        for lo in range(0, len(z), 512):
            rows = slice(lo, lo + 512)
            d = np.minimum.reduceat(cdist(z[rows], points, "cityblock"), start, axis=1)
            d[u[rows, None] == np.asarray(keys)[None, :]] = np.inf
            out[rows, c] = np.partition(d, 1, axis=1)[:, 1] / z.shape[1]
    if not np.isfinite(out).all():
        raise ValueError("Invalid donor distances")
    return out


def residual(a, cfg):
    """Preserve every automatic change of the frozen previous layer."""
    policies, s = previous(a, cfg)
    prior = policies["full"]
    take = prior[a["idx"]] == 2
    return dict(
        prior=prior,
        idx=a["idx"][take],
        keep=a["keep"],
        previous=s["probabilities"][take],
        shifted=s["adapted"][take],
        **{k: a[k][take] for k in ("x", "bank", "prob", "support", "mixture", "v")},
    )


def evidence(a, d, cfg):
    x, v, b, base, shifted, support, mix = [
        a[k] for k in ("x", "v", "bank", "prob", "shifted", "support", "mixture")
    ]
    n = len(x)
    risks(base)
    risks(shifted)
    if (
        v.shape != (n, 8)
        or b.shape != (n, 12)
        or d.shape != (n, 3)
        or x.shape != (n, 65)
        or base.shape != shifted.shape
        or len(base) != n
        or support.shape != (n,)
        or mix.shape != (n,)
        or any(not np.isfinite(r).all() for r in (v, b, x, d, support, mix))
        or (v < 0).any()
        or (d < 0).any()
        or ((support < 0) | (support > 1) | (mix < 0) | (mix > 1)).any()
    ):
        raise ValueError("Invalid fusion evidence")
    other = np.minimum(d[:, 0], d[:, 2])
    ratio = (d[:, 1] + 1e-6) / (other + 1e-6)
    margin = 1 - ratio
    yes, no = v[:, 6], v[:, 7]
    total = yes + no
    # The anchor stratum reuses the previously published timing criteria.
    anchor = (b[:, 7] > 0.4) & (x[:, 0] < 0.7) & (x[:, 1] > 1.2) & (yes >= 60) & (yes > 3 * no)
    consensus = (
        (base[:, 1] > 0.8)
        & (base[:, 2] < 0.06)
        & (x[:, 0] < 0.7)
        & (mix > 0.75)
        & (yes >= 10)
        & (x[:, 2] < 1.9)
        & (b[:, 2] > 0.25)
        & (yes > 3 * no)
        & (support > 0.4)
    )
    # Three distinct donors per class. Anchors may be ambiguous but must be
    # within the independently calibrated S distance and ratio envelopes.
    if not (
        0 <= cfg["weight"] <= 1
        and 0 <= cfg["margin"] <= 1
        and all(np.isfinite(cfg[k]) and cfg[k] > 0 for k in ("ratio", "radius"))
    ):
        raise ValueError("Invalid calibration")
    ok = (d[:, 1] <= cfg["radius"]) & np.where(anchor, ratio <= cfg["ratio"], margin > cfg["margin"])
    eligible = consensus | anchor
    # Weighted pool of two priors before any RR update. Keep total S+V mass fixed.
    weight = cfg["weight"]
    mixed = weight * base + (1 - weight) * shifted
    mass = mixed[:, 1] + mixed[:, 2]
    prior = np.divide(mixed[:, 1], mass, out=np.zeros(n), where=mass > 0)
    # Discount repeated, correlated pseudo-votes and temper the prototype likelihood.
    reliability = support * total / (total + 24)
    rr = np.log((yes + 1) / (no + 1)) * np.sqrt(np.minimum(total, 100)) * reliability
    morph = np.clip(4 * margin, -1, 1)

    def posterior(loglr):
        p = mixed.copy()
        p[:, 1] = mass * expit(logit(prior.clip(1e-7, 1 - 1e-7)) + loglr)
        p[:, 2] = mass - p[:, 1]
        return p

    p = posterior(np.where(eligible, rr + morph, 0))
    keep, change = risks(p)
    benefit = keep - change
    # Increase the required saving for weak timing support, prototype disagreement
    # and instability of the underlying prevalence adjustment.
    penalty = (
        0.2 * (1 - reliability) + 0.25 * np.clip(-margin, 0, 1) + np.abs(base[:, 1] - shifted[:, 1])
    )
    return dict(
        probabilities=p,
        eligible=eligible,
        anchor=anchor,
        verified=ok,
        margin=margin,
        reliability=reliability,
        keep_cost=keep,
        change_cost=change,
        benefit=benefit,
        penalty=penalty,
        alternative=np.subtract(*risks(posterior(rr))),
        without_margin=penalty - 0.25 * np.clip(-margin, 0, 1),
    )


def evaluate(a, person, cfg):
    if not person or not isinstance(person, str):
        raise ValueError("Missing canonical patient")
    d = distances(a["x"], np.repeat(person, len(a["idx"])), cfg["donors"])
    s = evidence(a, d, cfg)
    eligible = s["eligible"]
    verified = eligible & s["verified"]
    limit = cfg["floor"] + s["penalty"]
    if not np.isfinite(limit).all() or not 0 <= cfg["floor"] <= 1:
        raise ValueError("Invalid risk threshold")
    accept = verified & (s["benefit"] > limit)

    def select(mask):
        return revise(a["prior"], a["keep"], a["idx"], mask)

    policies = dict(
        static=select(verified & (s["benefit"] > cfg["floor"])),
        no_donors=select(eligible & (s["alternative"] > cfg["floor"] + s["without_margin"])),
        no_repeat=select(accept & ~s["anchor"]),
        full=select(accept),
        strict=select(accept & (s["benefit"] > limit + 0.1)),
    )
    s["limit"] = limit
    s["route"] = np.select([accept & s["anchor"], accept, eligible], [2, 1, 3], 0)
    return policies, s
