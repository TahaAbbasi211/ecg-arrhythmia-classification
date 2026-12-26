"""Portable inference for the two-lead fusion and ventricular metric."""

import hashlib
import numpy as np
from scipy.special import softmax

MODES = ("full", "replicate", "no_replay", "no_balance", "no_shape", "ce_only", "blind42", "blind73")


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def morphology(a):
    """Unit-normalized QRS on each lead, retaining the ordering of both leads."""
    if a.ndim != 2 or a.shape[1] != 307 or not np.isfinite(a).all():
        raise ValueError("Invalid morphology features")
    q = a[:, -128:].reshape(len(a), 2, 64)[:, :, :32]
    return unit(q - q.mean(axis=2, keepdims=True))


def design(a, blind=False):
    w = morphology(a)
    start = 29 if blind else 0
    return np.column_stack(
        [a[:, start:179], w.reshape(len(a), 64), np.diff(w, axis=2).reshape(len(a), 62)]
    ).astype(np.float32)


def forward(x, state):
    a = ((x - state["mean"]) / state["scale"]).clip(-5, 5)
    h = np.maximum(0, a @ state["w1"].T + state["b1"])
    z = unit(h @ state["w2"].T + state["b2"])
    logits = 8 * z @ unit(state["head"]).T
    return z, softmax(logits, axis=1)


def load():
    from scripts.dro_report import read
    from scripts.verify_assets import digest
    from src.research import REPORT

    cfg = read("mr-frozen")
    if cfg["parent"] != digest(REPORT / "ha-frozen.json"):
        raise ValueError("Changed domain calibration")
    models = []
    for mode in MODES:
        path = REPORT / f"mr-{mode}.npz"
        if hashlib.sha256(path.read_bytes()).hexdigest() != cfg["models"][mode]["sha256"]:
            raise ValueError("Changed metric checkpoint")
        with np.load(path, allow_pickle=False) as state:
            models.append(dict(state))
    return cfg, models


def score(inputs, p, valid, ranks, base, models):
    """Keep N, S and previous abstentions fixed. Score V and F without support labels."""
    from src.domain_review import features

    ids, a, _ = features(inputs, p, valid, ranks)
    if not len(ids):
        return ids, np.empty((0, 3 + 2 * len(MODES))), np.empty((0, len(MODES)))
    x = design(a)
    blind = design(a, True)
    encoded = [
        forward(blind if name.startswith("blind") else x, model)
        for name, model in zip(MODES, models, strict=True)
    ]
    ev = evidence(a, p[ids], encoded)
    rel = np.column_stack([s[:, 2] / s[:, 1:].sum(1) for _, s in encoded])
    keep = np.isin(p[ids], [2, 3]) & (p[ids] == base[ids])
    return ids[keep], ev[keep], rel[keep]


def evidence(a, p, encoded):
    """For each V/F candidate find anchors of the opposite class in this recording."""
    if p.shape != (len(a),) or not np.isin(p, [2, 3, 4, 6]).all():
        raise ValueError("Invalid metric candidates")
    rank = a[:, :2].min(1)
    match = np.where(p == 2, a[:, 27], a[:, 23])
    rival = np.where(p == 2, a[:, 23], a[:, 27])
    data = [rank, match, match - rival]
    for z, prob in encoded:
        nearest = np.full(len(a), -1.0)
        for source, target in ((2, 3), (3, 2)):
            ids = np.flatnonzero((p == source) & (rank >= 0.45))
            trusted = rank >= 0.7 if target == 3 else a[:, :2].max(1) <= 0.25
            anchors = np.flatnonzero((p == target) & trusted)
            if not len(ids) or not len(anchors):
                continue
            anchors = anchors[np.linspace(0, len(anchors) - 1, min(len(anchors), 256), dtype=int)]
            nearest[ids] = (z[ids] @ z[anchors].T).max(1)
        data.extend([np.where(p == 2, prob[:, 2], prob[:, 1]), nearest])
    return np.column_stack(data)


def eligible(a, rule):
    threshold, cosine, shape, margin, rank = rule
    return (
        (a[:, 3] >= threshold)
        & (a[:, 4] >= cosine)
        & (a[:, 1] >= shape)
        & (a[:, 2] >= margin)
        & (a[:, 0] >= rank)
    )


VARIANTS = (
    "paired",
    *MODES,
    "v_only",
    "f_only",
    "strict",
    "loose",
    "corroborated",
    "triage",
    "agreement",
    "sparse",
)


def decide(ids, p, ev, cfg, variant="paired"):
    """Apply at most three direct corrections in each direction per recording."""
    if (
        variant not in VARIANTS
        or ev.shape != (len(ids), 3 + 2 * len(MODES))
        or p.shape != ids.shape
        or not np.isfinite(ev).all()
        or len(set(ids)) != len(ids)
        or not np.isin(p, [2, 3]).all()
    ):
        raise ValueError("Invalid metric evidence")
    # Complement the existing domain review, which requires at least five
    # parent F anchors. Avoid overriding recurrent V/F clusters.
    sparse = variant == "sparse"
    if sparse and not 1 <= np.count_nonzero(p == 3) <= cfg["cap"]:
        return {}
    if sparse:
        variant = "triage"
    if variant in MODES:
        offset = 3 + 2 * MODES.index(variant)
        stats = ev[:, offset : offset + 2]
    else:
        stats = np.minimum(ev[:, 3:5], ev[:, 5:7])
    a = np.column_stack([ev[:, :3], stats])
    updates = {}
    for source, target, route in ((2, 3, "to_F"), (3, 2, "to_V")):
        if (variant == "v_only" and target != 2) or (variant == "f_only" and target != 3):
            continue
        rule = cfg["rules"][route]
        if variant == "strict":
            rule = np.maximum(
                rule, [0.9, 0.9, 0.98, 0.05, 0.7] if target == 3 else [0.9, 0.9, 0.9, -2, 0.45]
            )
        elif variant == "loose":
            rule = [0.7, 0.5, 0.9, 0, 0.5] if target == 3 else [0.7, 0.5, 0.8, -2, 0.45]
        if variant in ("corroborated", "triage", "agreement"):
            # Exploratory follow-up. Blind scores cannot use the upstream labels or ranks.
            blind = np.minimum(ev[:, -4:-2], ev[:, -2:])
            if target == 3:
                # Require separation from V even if both embeddings agree.
                allowed = eligible(a, [0.7, 0.6, 0.925, 0.05, 0.8]) & (a[:, 1] - a[:, 2] < 0.9)
                if variant == "agreement":
                    allowed &= blind[:, 0] >= 0.5
            else:
                morphology = (a[:, 1] >= 0.9) & (a[:, 2] >= 0.2) & (a[:, 0] >= 0.45)
                allowed = morphology & (blind[:, 0] >= 0.5) & (blind[:, 1] >= 0.75)
                if variant == "triage":
                    for j in np.flatnonzero((p == 3) & morphology & ~allowed)[: cfg["cap"]]:
                        updates[int(ids[j])] = 6
        else:
            allowed = eligible(a, rule)
        keep = np.flatnonzero((p == source) & allowed)
        order = np.lexsort((ids[keep], -a[keep, 4], -a[keep, 3]))
        for i in keep[order[: cfg["cap"]]]:
            updates[int(ids[i])] = target
    return updates
