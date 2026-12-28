"""Patient-local P-region clustering and competing morphology evidence on a fixed grid."""

import numpy as np
from src import portable, pipeline
from src.beat_reclassification import centered
from src.p_rhythm import pre_region, rhythm
from src.peak_validation import NAMES

SUMMARY = ("pre", "mass", "width", "qrs", "rr", "p_near", "q_near", "r_near", "joint", "votes")
FIELDS = (
    "coupling",
    "pause",
    "sum_rr",
    "mad",
    "short_context",
    "long_context",
    "n_rate",
    "s_rate",
    "v_rate",
    "lag",
    "energy",
    "a_slope",
    "b_slope",
    "n_coupling",
    "s_coupling",
    *(f"{label}_{k}" for label in "NS" for k in SUMMARY),
    "v_qrs",
    "v_pre",
    "v_rr",
    "v_joint",
    "v_votes",
    "N_aligned",
    "N_shift",
    "S_aligned",
    "S_shift",
)


def normalize(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-8)


def cluster(shapes, cap=6):
    """Deterministic spherical k-means with farthest-first seeds on one recording."""
    if shapes.ndim != 2 or len(shapes) < 3 or not np.isfinite(shapes).all():
        raise ValueError("Invalid morphology bank")
    shapes = normalize(shapes)
    centers = [normalize(shapes.mean(0))]
    for _ in range(1, min(cap, len(shapes) // 6)):
        nearest = (shapes @ np.stack(centers).T).max(1)
        if nearest.min() > 0.98:
            break
        centers.append(shapes[nearest.argmin()])
    centers = np.stack(centers)
    for _ in range(12):
        labels = (shapes @ centers.T).argmax(1)
        updated = np.stack([normalize(shapes[labels == j].mean(0)) for j in np.unique(labels)])
        if centers.shape == updated.shape and np.allclose(updated, centers, atol=1e-7):
            break
        centers = updated
    return (shapes @ centers.T).argmax(1)


def bank(ids, pre, qrs, rr):
    labels = cluster(pre[ids])
    groups = [ids[labels == j] for j in np.unique(labels) if (labels == j).sum() >= 3]
    if not groups:
        return None
    centers = normalize(np.stack([pre[g].mean(0) for g in groups]))
    width = np.array([np.median(1 - pre[g] @ c) for g, c in zip(groups, centers, strict=True)])
    return (
        centers,
        np.array([len(g) / len(ids) for g in groups]),
        width,
        np.stack([np.median(qrs[g], axis=0) for g in groups]),
        np.stack([np.median(rr[g], axis=0) for g in groups]),
    )


def q_error(w, target):
    return (
        np.linalg.norm(w - target, axis=-1)
        / np.maximum((np.linalg.norm(w, axis=-1) + np.linalg.norm(target, axis=-1)) * 0.5, 1e-7)
    ).max(-1)


def local(i, ids, pre, qrs, rr):
    j = np.searchsorted(ids, i)
    ix = ids[max(0, j - 100) : j + 101]
    ix = ix[ix != i]
    if not len(ix):
        return [2.0, 2.0, 2.0, 3.0, 0.0]
    pd = 1 - pre[ix] @ pre[i]
    qd = q_error(qrs[ix], qrs[i])
    rd = abs(rr[ix] - rr[i]).mean(1)
    score = 0.32 * pd + qd + 1.6 * rd
    best = np.argsort(score, kind="stable")[:3]
    return [
        pd[best].mean(),
        qd[best].mean(),
        rd[best].mean(),
        score[best].mean(),
        np.log1p(((rd < 0.085) & (qd < 0.6)).sum()),
    ]


def features(signal, fs, p, x, base, prior, keep, filter_fn=portable.filtfilt):
    """Treat original N and S calls as imperfect anchors. No recurrent overrides."""
    signal = np.asarray(signal, float)
    if (
        signal.ndim != 2
        or signal.shape[1] != 2
        or p.ndim != 1
        or keep.dtype != bool
        or not np.issubdtype(p.dtype, np.integer)
        or (np.diff(p) <= 0).any()
        or any(v.shape != p.shape for v in (base, prior, keep))
        or x.shape != (len(p), len(NAMES))
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid signal or peak grid")
    good = keep & (x[:, 0] >= 100) & (x[:, 1] >= 90)
    good[:3] = False
    good[-3:] = False
    pools = [np.flatnonzero(good & (base == j)) for j in range(3)]
    targets = np.flatnonzero(good & (base == 2) & (prior == 2))
    empty = np.empty(0, int), np.empty((0, len(FIELDS)))
    if not len(targets) or len(pools[0]) < 24 or len(pools[1]) < 8:
        return empty
    main, _ = pipeline._load_sos()
    leads = np.column_stack(
        [filter_fn(main, portable.to_360hz(portable.sanitize_signal(s, fs), fs)) for s in signal.T]
    )
    if p[0] < 90 or p[-1] + 110 > len(leads):
        raise ValueError("Insufficient beat context")
    pre = pre_region(leads[p[:, None] + np.arange(-88, -24)].transpose(0, 2, 1))
    qrs = centered(leads[p[:, None] + np.arange(-32, 37, 2)].transpose(0, 2, 1))
    energy = np.linalg.norm(pre, axis=-1) / np.maximum(np.linalg.norm(qrs, axis=-1), 1e-7)
    pre = normalize(normalize(pre[:, :, ::2]).reshape(len(p), -1))
    seq = rhythm(p)
    rr = seq[:, 2:4]
    banks = [bank(ids, pre, qrs, rr) for ids in pools[:2]]
    if any(b is None for b in banks):
        return empty
    # Keep both leads synchronized while allowing a displaced primary peak.
    # Shifts affect only template evidence. The decision grid stays fixed.
    shifts = np.arange(-16, 17, 2)
    window = shifts[:, None] + np.arange(-32, 37, 2)
    reference = [np.median(qrs[ids], axis=0) for ids in pools[:2]]
    result = []
    for i in targets:
        ids = np.arange(max(0, i - 60), min(len(p), i + 61))
        ids = ids[keep[ids] & (ids != i)]
        intervals = x[ids, 0]
        med = np.median(intervals)
        coupling, pause = x[i, :2] / med
        ctx = np.exp(seq[i, [0, 1, 4, 5]]) / med
        row = [
            coupling,
            pause,
            coupling + pause,
            np.median(abs(intervals - med)) / med,
            ctx.min(),
            ctx.max(),
            *[(base[ids] == j).mean() for j in range(3)],
            x[i, NAMES.index("lag")] / 360,
            energy[i].max(),
            x[i, NAMES.index("a_relative_slope")],
            x[i, NAMES.index("b_relative_slope")],
            *[x[pool, 0].mean() / med for pool in pools[:2]],
        ]
        for pool, (centers, mass, width, q, r) in zip(pools[:2], banks, strict=True):
            pd = 1 - centers @ pre[i]
            j = pd.argmin()
            row.extend(
                [
                    pd[j],
                    mass[j],
                    width[j],
                    q_error(q[j], qrs[i]),
                    abs(r[j] - rr[i]).mean(),
                    *local(i, pool, pre, qrs, rr),
                ]
            )
        row.extend(local(i, pools[2], pre, qrs, rr))
        shifted = centered(leads[p[i] + window].transpose(0, 2, 1))
        for target in reference:
            errors = q_error(shifted, target)
            j = errors.argmin()
            row.extend([errors[j], abs(shifts[j]) / 16])
        result.append(row)
    return targets, np.asarray(result, float)
