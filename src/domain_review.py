"""Offline two-lead hierarchical fusion rescoring with unlabeled domain descriptors."""

import numpy as np
from scipy.special import expit, logit
from src.active_review import waveform


def features(x, p, valid, ranks):
    n = len(p)
    if (
        x.shape != (n, 278)
        or ranks.shape != (n, 2)
        or valid.shape != (n,)
        or valid.dtype != bool
        or not np.isfinite(x).all()
        or not ((ranks >= 0) & (ranks <= 1)).all()
        or not np.isin(p, [0, 1, 2, 3, 4, 6]).all()
    ):
        raise ValueError("Invalid patient timeline")
    ids = np.flatnonzero(valid & (np.isin(p, [2, 3, 6]) | ((p == 4) & (ranks.min(1) >= 0.3))))
    if not len(ids):
        return ids, None, None
    wave = waveform(x)
    rr = x[:, 0].clip(0.2, 3)
    q = np.quantile(rr[valid], [0.1, 0.5, 0.9])
    burden = np.isin(p, [2, 3, 6])
    # Domain features use the complete recording, never reference annotations.
    domain = np.array(
        [
            q[1],
            (q[2] - q[0]) / q[1],
            np.log1p(100 * burden.mean()),
            np.log1p(1000 * (p == 3).mean()),
            np.median(x[valid, 55]),
            np.median(x[valid, 103]),
        ]
    )
    columns = [
        ranks[ids],
        (p[ids, None] == np.array([2, 3, 4, 6])).astype(float),
        rr[ids] / q[1],
        x[ids, 1] / q[1],
        (rr[ids] - q[1]) / max(0.04, q[2] - q[0]),
    ]
    for window in (8, 64):
        lo, hi = np.maximum(0, ids - window), np.minimum(n, ids + window + 1)
        for series in (burden, p == 3, rr, ranks.min(1)):
            pref = np.r_[0, np.cumsum(series, dtype=float)]
            columns.append((pref[hi] - pref[lo]) / (hi - lo))
    # Compare both leads to evenly spaced, high confidence N, V and F templates.
    # Exclude an event's own template, including on very short recordings.
    for c in (0, 2, 3):
        trusted = (ranks.min(1) > 0.55) if c == 3 else (ranks.max(1) < 0.25)
        pool = np.flatnonzero((p == c) & valid & trusted)
        if not len(pool):
            columns.append(np.full((len(ids), 4), -1.0))
            continue
        pool = pool[np.linspace(0, len(pool) - 1, min(len(pool), 96), dtype=int)]
        sims = np.stack([wave[ids, lead] @ wave[pool, lead].T for lead in range(2)], axis=2)
        sims[ids[:, None] == pool] = -1
        worst = sims.min(2)
        columns.extend([sims.max(1), worst.max(1), (worst > 0.93).mean(1)])
    return ids, np.column_stack([*columns, x[ids]]).astype(np.float32), domain


def views(a):
    context, x = a[:, :-278], a[:, -278:]
    return (
        np.column_stack([context, x[:, :150]]),
        np.column_stack([context[:, 2:], x[:, :8], x[:, 150:]]),
        np.column_stack([context, x[:, :8], x[:, 54:85], x[:, 102:133]]),
    )


def calibration_inputs(scores, d, mu, scale, adaptive):
    logits = logit(np.clip(scores, 1e-5, 1 - 1e-5))[:, None]
    if not adaptive:
        return logits
    profile = np.broadcast_to(np.clip((d - mu) / scale, -2, 2), (len(scores), len(mu)))
    return np.column_stack([logits, profile, profile * logits / 4])


def calibrated(scores, d, cfg):
    a = calibration_inputs(scores, d, cfg["mean"], cfg["scale"], cfg["adaptive"])
    return expit(a @ np.asarray(cfg["coef"]) + cfg["bias"])


MODES = ("full", "global", "no_hierarchy", "no_uncertainty")


def estimate(raw, mode):
    # Shape [events, experts, heads]. Head one recognizes V or F.
    # Head two distinguishes F conditional on the ventricular family.
    family = raw[:, :, 0]
    experts = raw[:, :, 1] if mode == "no_hierarchy" else family * raw[:, :, 1]
    uncertainty = experts.std(1)
    estimate = experts.mean(1)
    if mode != "no_uncertainty":
        estimate = np.maximum(1e-6, estimate - 0.75 * uncertainty)
    return estimate, uncertainty


def combine(raw, d, cal, mode="full"):
    s, u = estimate(raw, mode)
    return calibrated(s, d, cal), u


def inference(x, p, valid, ranks, models, cfg):
    """Return original detector indices and paired scores for every variant."""
    from src.ns_rhythm import predict

    ids, a, d = features(x, p, valid, ranks)
    if not len(ids):
        return ids, np.empty((0, 3 + len(MODES))), np.empty(0)
    raw = np.stack(
        [
            np.column_stack([predict(net, matrix) for net in pair])
            for matrix, pair in zip(views(a), models, strict=True)
        ],
        axis=1,
    )
    outputs = [combine(raw, d, cfg["modes"][mode]["cal"], mode) for mode in MODES]
    return (
        ids,
        np.column_stack([a[:, :2].min(1), a[:, 23], a[:, 27], *[s for s, _ in outputs]]),
        outputs[0][1],
    )


VARIANTS = (*MODES, "locked_v", "rescue_only", "score_only", "guarded")


def qualifies(c, s, r, v, f, rule):
    low, rank, shape, ceiling = rule
    if c == "veto":
        return (s <= low) & (r <= rank) & (v >= shape) & (f <= ceiling)
    return (s >= low) & (r >= rank) & (f >= shape) & (v <= ceiling)


def candidates(p, decisions, ids, scores, uncertainty, cfg):
    """Keep every evaluable F and every possible rescue for any selector."""
    use = (p[ids] == 3) | (scores[:, 3:].max(1) >= cfg["floor"])
    rows = []
    for i, sc, u in zip(ids[use], scores[use], uncertainty[use], strict=True):
        source = 6 if i in decisions and decisions[i][1] == "REVIEW" else p[i]
        rows.append([int(i), int(p[i]), int(source), float(u), *sc.tolist()])
    return rows


def changes(items, cfg, variant="full"):
    """Use only the detection index, original and parent calls, spread and model outputs."""
    if variant not in VARIANTS:
        raise ValueError("Unknown selector")
    column = MODES.index(variant) if variant in MODES else 0
    queue = {}
    support = sum(row[2] == 3 for row in items)
    for i, p, src, u, r, v, f, *scores in items:
        if (
            p not in (2, 3, 4, 6)
            or src not in ((3, 6) if p == 3 else (p,))
            or len(scores) != len(MODES)
            or not all(0 <= a <= 1 for a in [u, r, *scores])
            or not all(-1.001 <= a <= 1.001 for a in [v, f])
        ):
            raise ValueError("Invalid candidate")
        s = scores[column]
        c = "veto" if src == 3 else "ventricular" if src == 2 else "rescue"
        if (variant == "locked_v" and src == 2) or (variant == "rescue_only" and src in (2, 3)):
            continue
        if variant == "guarded" and src != 3:
            # Revised after inspecting the original replays. Require separation
            # from V templates and agreement across the three experts.
            if support < 5 or u > 0.10:
                continue
            if src == 2:
                keep = s >= 0.20 and r >= 0.80 and f >= 0.985 and f - v >= 0.15
            else:
                keep = s >= 0.15 and r >= 0.90 and f >= 0.95 and (f - v >= 0.05 or s >= 0.80)
        elif variant == "score_only":
            keep = s <= 0.02 if src == 3 else s >= 0.6
        else:
            keep = qualifies(c, s, r, v, f, cfg["rules"][c])
        if keep:
            queue.setdefault(c, []).append((s if src == 3 else -s, i))
    return {i: 6 if c == "veto" else 3 for c, q in queue.items() for _, i in sorted(q)[: cfg["cap"]]}
