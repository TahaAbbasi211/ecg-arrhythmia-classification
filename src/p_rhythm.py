"""Two-lead pre-QRS and rhythm recurrence for offline V reclassification."""

import numpy as np
from scipy.ndimage import uniform_filter1d
from src import portable, pipeline
from src.beat_reclassification import FIELDS as BEAT_FIELDS, centered
from src.peak_validation import NAMES

FIELDS = (
    "support",
    "qrs",
    "pre",
    "timing",
    "history",
    "spread",
    "competing",
    "v_distance",
    "p_quality",
    "rank",
)


def pre_region(raw):
    """Suppress linear drift and very fast changes in the putative P region."""
    smooth = uniform_filter1d(raw, size=5, axis=-1, mode="nearest")
    line = (
        np.linspace(0, 1, raw.shape[-1])
        * (smooth[..., -4:].mean(-1) - smooth[..., :4].mean(-1))[..., None]
    )
    return centered(smooth - line)


def rhythm(p):
    """Log RR across three preceding and three following cycles."""
    rr = np.diff(p).astype(float)
    index = np.arange(len(p))[:, None] + np.arange(-3, 3)
    return np.log(rr[index.clip(0, len(rr) - 1)])


def difference(bank, i, ids):
    """Symmetric relative error with a floor for nearly flat pre-QRS windows."""
    a, b = bank[i], bank[ids]
    return np.linalg.norm(b - a, axis=-1) / np.maximum(
        (np.linalg.norm(b, axis=-1) + np.linalg.norm(a, axis=-1)) / 2, 1e-7
    )


def components(i, ids, q, pre, seq):
    shape = difference(q, i, ids).max(1)
    atrial = difference(pre, i, ids).mean(1)
    rr = np.abs(seq[ids] - seq[i])
    return np.column_stack((shape, atrial, rr[:, 2:4].mean(1), rr[:, [0, 1, 4, 5]].mean(1)))


def distance(c):
    return c[..., 0] + 0.22 * c[..., 1] + 1.25 * c[..., 2] + 0.45 * c[..., 3]


def neighbors(i, idx, p):
    j = np.searchsorted(idx, i)
    ids = idx[max(0, j - 100) : j + 101]
    return ids[(ids != i) & (abs(p[ids] - p[i]) <= 180 * 360)]


def features(signal, fs, p, x, base, keep, z, prior, filter_fn=portable.filtfilt):
    """Patient-local evidence. Anchors are unmodified calls on the original grid."""
    signal = np.asarray(signal, float)
    if (
        signal.ndim != 2
        or signal.shape[1] != 2
        or p.ndim != 1
        or keep.dtype != bool
        or any(a.shape != p.shape for a in (base, keep, prior))
        or x.shape != (len(p), len(NAMES))
        or z.shape != (len(p), len(BEAT_FIELDS))
        or not np.isfinite(x).all()
        or not np.isfinite(z).all()
        or np.any(np.diff(p) <= 0)
        or not np.issubdtype(p.dtype, np.integer)
    ):
        raise ValueError("Invalid timeline or evidence")
    out = np.zeros((len(p), 2, len(FIELDS)))
    good = keep & (x[:, NAMES.index("agreement")] == 1) & (x[:, 0] > 108) & (x[:, 1] > 95)
    good[:3] = False
    good[-3:] = False
    queries = np.flatnonzero(
        good & (prior == 2) & (base == 2) & (z[:, 0] >= 12) & (z[:, 1] + 0.5 * z[:, 2] < 1.7)
    )
    if not len(queries):
        return out
    main, _ = pipeline._load_sos()
    leads = np.column_stack(
        [filter_fn(main, portable.to_360hz(portable.sanitize_signal(s, fs), fs)) for s in signal.T]
    )
    if p[0] < 90 or p[-1] + 110 > len(leads):
        raise ValueError("Insufficient beat context")

    def windows(step):
        return leads[p[:, None] + step].transpose(0, 2, 1)

    q = centered(windows(np.arange(-32, 37, 2)))
    pre = pre_region(windows(np.arange(-88, -24)))
    energy = np.linalg.norm(pre, axis=-1) / np.maximum(np.linalg.norm(q, axis=-1), 1e-7)
    seq = rhythm(p)
    pools = [np.flatnonzero(good & (base == j)) for j in range(3)]
    # Calibrate local distance ranks with held-out original anchors from this recording.
    scales = []
    for anchors in pools[:2]:
        ref = []
        for i in anchors[np.linspace(0, len(anchors) - 1, min(len(anchors), 64), dtype=int)]:
            ids = neighbors(i, anchors, p)
            if len(ids) >= 3:
                d = distance(components(i, ids, q, pre, seq))
                ref.append(np.partition(d, 2)[:3].mean())
        scales.append(np.sort(ref))
    for i in queries:
        matches = []
        for pool in pools:
            ids = neighbors(i, pool, p)
            c = components(i, ids, q, pre, seq)
            d = distance(c)
            ix = np.argsort(d, kind="stable")[:3]
            matches.append((c[ix], d[ix]))
        for target in (0, 1):
            c, d = matches[target]
            ref = scales[target]
            if len(d) < 3 or len(ref) < 6:
                continue
            other = matches[1 - target][1]
            ventricular = matches[2][1]
            rank = (np.searchsorted(ref, d.mean(), side="right") + 1) / (len(ref) + 1)
            out[i, target] = (
                len(ref),
                *c.mean(0),
                d.std(),
                other.min(initial=3.0),
                ventricular.min(initial=3.0),
                energy[i].max(),
                rank,
            )
    return out


def uncertainty(f, z, target, mode="full"):
    """Lower is stronger evidence. Ineligible events have infinite uncertainty."""
    if mode not in ("full", "no_pre_gate", "no_context_gate", "no_rank"):
        raise ValueError("Unknown comparison")
    if (
        target not in (0, 1)
        or f.shape != (len(z), 2, len(FIELDS))
        or z.shape != (len(f), len(BEAT_FIELDS))
        or not np.isfinite(f).all()
        or not np.isfinite(z).all()
        or (f < 0).any()
        or (z < 0).any()
    ):
        raise ValueError("Invalid recurrence features")
    a = f[:, target]
    count, q, pre, rr, history, spread, other, vent, energy, rank = a.T
    dist = distance(a[:, 1:5])
    normal_error = z[:, 1] + 0.5 * z[:, 2]
    prev, post = z[:, 4], z[:, 5]
    allowed = (count >= 6) & (normal_error < 0.95) & (post > 0.7) & (post < 1.4) & (dist > 0)
    if target == 0:
        # A close V neighbour can coexist with a nearly exact N match.
        allowed &= (
            (prev > 0.89) & (prev < 1.4) & (other > 1.4 * dist) & (vent > 1.05 * dist) & (vent > 0.25)
        )
    else:
        allowed &= (
            (prev < 0.78) & (z[:, 7] <= 1) & (other > 1.65 * dist) & (vent > 0.9 * dist) & (vent > 0.20)
        )
        if mode != "no_context_gate":
            allowed &= (z[:, 6] < 0.12) | (z[:, 9] >= 0.8)
    # Ablations keep the same nearest neighbours and remove individual gates.
    if mode != "no_pre_gate":
        allowed &= (energy > 0.035) & (pre < (1.0 if target == 0 else 0.8))
    if mode != "no_context_gate":
        allowed &= (history < 0.35) & (rr < 0.16)
    if mode != "no_rank":
        allowed &= rank < 0.8
    score = dist + spread + 0.15 * normal_error
    if mode != "no_rank":
        score += 0.20 * rank
    return np.where(allowed, score, np.inf)


def revise(prior, keep, idx, f, z, limits, mode="full"):
    if (
        prior.ndim != 1
        or keep.dtype != bool
        or keep.shape != prior.shape
        or idx.shape != (len(f),)
        or not np.issubdtype(idx.dtype, np.integer)
        or (np.diff(idx) <= 0).any()
        or (idx < 0).any()
        or (idx >= len(prior)).any()
    ):
        raise ValueError("Misaligned peak evidence")
    out = prior.copy()
    for target, label in enumerate("NS"):
        limit = limits[label]
        if not 0 <= limit <= 1.2:
            raise ValueError("Invalid limit")
        risk = uncertainty(f, z, target, mode)
        update = (prior[idx] == 2) & keep[idx] & (risk < limit)
        out[idx[update]] = target
    return out
