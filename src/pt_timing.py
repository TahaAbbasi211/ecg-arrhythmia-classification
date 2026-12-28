"""Two-lead timing evidence for offline review of premature V calls."""

import numpy as np
from src import portable, pipeline

FIELDS = (
    "coupling",
    "pause",
    "interval",
    "local_s",
    "s_count",
    "s_fraction",
    "v_fraction",
    "rr_distance",
    "rr_support",
    "early_rank",
    "p_to_r",
    "p_delta",
    "p_similarity",
    "p_support",
    "residual",
    "t_fraction",
    "prominence",
    "q_change",
    "q_to_s",
    "width_ratio",
    "aberrant",
    "s_normal",
    "p_advantage",
)
PRE = np.arange(-76, -23)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def detrend(x):
    start = x[:, :6].mean(1, keepdims=True)
    end = x[:, -6:].mean(1, keepdims=True)
    return x - start - (end - start) * np.linspace(0, 1, x.shape[1])[None, :, None]


def separate(wave, tail):
    """Estimate a residual deflection after subtracting the preceding beat's T template."""
    raw = detrend(wave)
    residual = detrend(wave - tail)
    smooth = sum(residual[:, j : j + 45] for j in range(9)) / 9
    energy = np.linalg.norm(smooth, axis=2)
    peak = np.argmax(energy, axis=1)
    amplitude = energy.max(1)
    ratio = amplitude / np.maximum(np.linalg.norm(raw, axis=2).max(1), 1e-6)
    prominence = amplitude / np.maximum(energy.mean(1), 1e-6)
    return -PRE[peak + 4], unit(smooth.reshape(len(wave), -1)), amplitude, ratio, prominence


def morphology(w):
    # A normalized slope profile and the central 80% of derivative energy.
    slope = np.diff(w, axis=1)
    power = (slope**2).sum(2).cumsum(1)
    power /= np.maximum(power[:, -1:], 1e-9)
    width = np.maximum(1, (power < 0.9).sum(1) - (power < 0.1).sum(1))
    return unit(slope.reshape(len(w), -1)), width


def candidates(p, base, prior, keep):
    if (
        p.ndim != 1
        or not np.issubdtype(p.dtype, np.integer)
        or (np.diff(p) <= 0).any()
        or keep.dtype != bool
        or any(a.shape != p.shape for a in (base, prior, keep))
    ):
        raise ValueError("Invalid timeline")
    if len(p) < 60:
        return None
    rr = np.diff(p, prepend=p[0])
    med = np.median(rr[1:])
    ok = keep & np.roll(keep, 1) & np.roll(keep, -1)
    ok[:2] = ok[-2:] = False
    normal = ok & (base == 0)
    anchors = np.flatnonzero(
        normal & np.roll(normal, -1) & (np.roll(rr, -1) >= 0.95 * med) & (rr > 0.8 * med)
    )
    early = ok & np.roll(normal, 1) & np.roll(normal, -1) & (rr >= 112) & (rr < 0.86 * med)
    early &= (np.roll(rr, -1) > 0.94 * med) & (np.roll(rr, -1) < 1.70 * med)
    bank = np.flatnonzero(early & (base == 1))
    ids = np.flatnonzero(early & (base == 2) & (prior == 2))
    if len(bank) < 12 or len(anchors) < 32 or not len(ids):
        return None
    return rr, med, anchors, bank, ids


def features(signal, fs, p, base, prior, keep, filter_fn=portable.filtfilt, subtract=True):
    """Use only the original predictions as templates. All times are at 360 Hz."""
    groups = candidates(p, base, prior, keep)
    if groups is None:
        return np.empty(0, int), np.empty((0, len(FIELDS)))
    rr, med, anchors, bank, ids = groups
    signal = np.asarray(signal, float)
    if signal.ndim != 2 or signal.shape[1] != 2:
        raise ValueError("Expected synchronized leads")
    sos, _ = pipeline._load_sos()
    leads = np.column_stack(
        [filter_fn(sos, portable.to_360hz(portable.sanitize_signal(s, fs), fs)) for s in signal.T]
    )
    if p[0] < 76 or p[-1] + 32 >= len(leads):
        raise ValueError("Insufficient signal")
    ix = np.r_[bank, ids]
    # Collect normal post-R samples before the next P region. Fade the
    # estimate out as the next atrial region approaches in the templates.
    end = int(0.95 * med)
    offset = rr[ix, None] + PRE
    decay = np.clip((end - 55 - offset) / 24, 0, 1)
    tails = leads[p[anchors, None] + np.arange(end)]
    q, width = morphology(leads[p[:, None] + np.arange(-28, 33)])
    tail = np.empty((len(ix), len(PRE), 2))
    for j, k in enumerate(ix):
        cost = (
            1
            - q[anchors] @ q[k - 1]
            + 0.3 * abs(rr[anchors] - rr[k - 1]) / med
            + 0.0003 * abs(anchors - k)
        )
        near = np.argpartition(cost, 23)[:24]
        tail[j] = np.median(tails[near][:, offset[j]], axis=0) * decay[j, :, None]
    if not subtract:
        tail.fill(0)
    lag, shape, amp, ratio, prom = separate(leads[p[ix, None] + PRE], tail)
    raw = unit(detrend(leads[p[ix, None] + PRE])[:, 4:-4].reshape(len(ix), -1))
    n = len(bank)
    main = unit(np.median(q[anchors], axis=0, keepdims=True))[0]
    change = 1 - q @ main
    normal_width = np.median(width[anchors])
    height = np.median(
        np.linalg.norm(np.ptp(leads[p[anchors, None] + np.arange(-28, 33)], axis=1), axis=1)
    )
    timing = np.column_stack((rr[ix], rr[ix + 1])) / med
    result = []
    for j, i in enumerate(ids, start=n):
        d = np.abs(timing[:n] - timing[j]).sum(1)
        close = np.argsort(d, kind="stable")[:12]
        sim = shape[:n] @ shape[j]
        delta = abs(lag[:n] - lag[j])
        match = sim[close] - 0.012 * delta[close]
        best = close[np.argsort(-match, kind="stable")[:3]]
        local = np.abs(bank - i) <= 120
        qr = 1 - q[bank[close]] @ q[i]
        wide = width[i] / normal_width
        result.append(
            [
                *timing[j],
                rr[i],
                local.sum(),
                n,
                n / len(p),
                np.mean(base == 2),
                d[close[:3]].mean(),
                (d < 0.10).sum(),
                np.mean(rr[bank] <= rr[i]),
                lag[j],
                delta[best].mean(),
                sim[best].mean(),
                ((d < 0.16) & (sim > 0.65) & (delta <= 8)).sum(),
                amp[j] / max(height, 1e-6),
                ratio[j],
                prom[j],
                change[i],
                np.sort(qr)[:3].mean(),
                wide,
                float(wide > 1.25 or change[i] > 0.30),
                np.median(change[bank]),
                sim[best].mean() - (raw[best] @ raw[j]).mean(),
            ]
        )
    x = np.array(result)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite timing features")
    return ids, x


def routes(x, control=None):
    """Return separate masks for normal-like and altered QRS morphology."""
    if x.ndim != 2 or x.shape[1] != len(FIELDS) or not np.isfinite(x).all():
        raise ValueError("Invalid timing evidence")
    f = dict(zip(FIELDS, x.T, strict=True))
    early = (
        (f["s_fraction"] >= 0.02)
        & (f["local_s"] >= 6)
        & (f["coupling"] < 0.72)
        & (f["pause"] >= 1.12)
        & (f["rr_distance"] < 0.05)
        & (f["width_ratio"] <= 1.15)
    )
    timed = (
        (f["p_support"] >= 3)
        & (f["p_delta"] <= 6)
        & (f["p_similarity"] > 0.60)
        & (f["residual"] > 0.02)
        & (f["residual"] < 0.095)
        & (f["p_to_r"] >= 40)
        & (f["p_to_r"] <= 66)
    )
    same = (f["q_change"] < 0.15) & (f["q_to_s"] < 0.05)
    changed = (f["aberrant"] == 1) & (f["width_ratio"] >= 0.90) & (f["v_fraction"] < 0.10)
    if control != "without_p":
        early &= timed
        changed &= (
            (f["p_delta"] <= 4) & (f["p_to_r"] >= 45) & (f["p_to_r"] <= 62) & (f["p_similarity"] > 0.72)
        )
    if control != "initial":
        # A long return interval can mimic an early S with a pause.
        # For altered QRS morphology require stronger evidence of both
        # prematurity and an atrial deflection above the T estimate.
        early &= f["coupling"] + f["pause"] <= 2.10
        changed &= f["coupling"] < 0.65
        if control != "without_p":
            changed &= f["residual"] >= 0.035
    if control not in ("initial", "pause_guard"):
        # A normal-like QRS is weak evidence when the patient has many
        # pseudo-S anchors. Limit this route to coupling of at most 450 ms.
        same &= f["interval"] <= 162
    return early & same, early & changed


def revise(prior, keep, idx, x, control=None):
    if (
        prior.ndim != 1
        or keep.dtype != bool
        or keep.shape != prior.shape
        or idx.shape != (len(x),)
        or not np.issubdtype(idx.dtype, np.integer)
        or (np.diff(idx) <= 0).any()
        or (idx < 0).any()
        or (idx >= len(prior)).any()
        or not keep[idx].all()
        or (prior[idx] != 2).any()
    ):
        raise ValueError("Expected distinct retained V candidates")
    normal, altered = routes(x, control)
    result = prior.copy()
    result[idx[normal if control == "normal_only" else normal | altered]] = 1
    return result
