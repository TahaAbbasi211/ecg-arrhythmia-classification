"""Patient-local QRS templates and timing consistency for V peak validation."""

import numpy as np
from src import portable, pipeline
from src.peak_validation import NAMES, ISOLATION, masks
from src.peak_risk import predict
from src.peak_burst import sustained

COLUMNS = (
    "anchors",
    "delay",
    "jitter",
    "residual",
    "enclosed",
    "energy_a",
    "energy_b",
    "shape_a",
    "shape_b",
    "template_a",
    "template_b",
    "paired_shape",
    "coherence",
)


def unit(w):
    w = w - w.mean(axis=-1, keepdims=True)
    return w / np.maximum(np.linalg.norm(w, axis=-1, keepdims=True), 1e-10)


def offset(peaks, other):
    """Signed nearest secondary lag with stable ties."""
    if len(other) == 0:
        return np.full(len(peaks), 360)
    j = np.searchsorted(other, peaks)
    left = other[np.maximum(0, j - 1)] - peaks
    right = other[np.minimum(len(other) - 1, j)] - peaks
    return np.where(abs(left) <= abs(right), left, right)


def features(signal, fs, p, base, x, filter_fn=portable.filtfilt):
    signal = np.asarray(signal, float)
    if (
        signal.ndim != 2
        or signal.shape[1] != 2
        or p.shape != base.shape
        or p.ndim != 1
        or x.shape != (len(p), len(NAMES))
        or not np.isfinite(x).all()
        or np.any(np.diff(p) <= 0)
    ):
        raise ValueError("Invalid lead pair or timeline")
    main, det = pipeline._load_sos()
    a, b = [
        filter_fn(main, portable.to_360hz(portable.sanitize_signal(raw, fs), fs)) for raw in signal.T
    ]
    if (p < 90).any() or (p + 110 > len(a)).any():
        raise ValueError("Insufficient beat context")
    aux = np.asarray(portable.detect_rpeaks(b, det, filter_fn=filter_fn), int)
    lag = offset(p, aux)
    np.testing.assert_array_equal(np.minimum(abs(lag), 360), x[:, NAMES.index("lag")])
    f = dict(zip(NAMES, x.T, strict=True))
    out = np.zeros((len(p), len(COLUMNS)))
    live = ~masks(base, x)["adaptive"]
    anchors = np.flatnonzero(
        live
        & (f["agreement"] == 1)
        & (f["b_contrast"] > 0.60)
        & (f["a_contrast"] > 0.60)
        & (f["a_square"] < 0.65)
        & (f["b_square"] < 0.65)
    )
    if len(anchors) < 6:
        return out
    # Short QRS windows aligned by the independently detected center on each lead.
    step = np.arange(-30, 31, 2)
    a_band, b_band = filter_fn(det, a), filter_fn(det, b)
    wa = a_band[p[anchors, None] + step]
    wb = b_band[(p[anchors] + lag[anchors])[:, None] + step]
    energies = np.stack([np.linalg.norm(w, axis=1) for w in (wa, wb)])
    bank = np.stack([unit(wa), unit(wb)])
    for i in np.flatnonzero((base == 2) & live):
        j = np.searchsorted(anchors, i)
        ids = np.arange(max(0, j - 12), min(len(anchors), j + 13))
        # Remove the focal peak before estimating delay or shaping templates.
        ids = ids[(anchors[ids] != i) & (abs(p[anchors[ids]] - p[i]) <= 60 * 360)]
        if len(ids) < 6:
            continue
        indices = anchors[ids]
        gaps = lag[indices]
        delay = int(np.rint(np.median(gaps)))
        jitter = np.median(abs(gaps - delay))
        residual = abs(offset(np.array([p[i] + delay]), aux)[0])
        left = indices[indices < i]
        right = indices[indices > i]
        enclosed = bool(
            len(left)
            and len(right)
            and left[-1] == i - 1
            and right[0] == i + 1
            and abs(lag[i - 1] - delay) <= 12
            and abs(lag[i + 1] - delay) <= 12
        )
        # Compare with the rolling median template and recurrent morphologies
        # under small shifts. The secondary center uses the expected delay,
        # never a distant peak assigned to another beat.
        window = p[i] + np.arange(-6, 7, 2)[:, None] + step
        signal_pair = np.stack([a_band[window], b_band[window + delay]])
        ratios = np.linalg.norm(signal_pair, axis=2).max(1) / np.maximum(
            1e-9, np.median(energies[:, ids], axis=1)
        )
        templates = bank[:, ids, :]
        norm = unit(signal_pair)
        similarity = np.max(norm @ templates.transpose(0, 2, 1), axis=1)
        shape = np.partition(similarity, -2, axis=1)[:, -2]
        median = unit(np.median(templates, axis=1))
        score = np.max(np.sum(norm * median[:, None, :], axis=2), axis=1)
        paired = np.max(np.min(similarity, axis=0))
        coherence = np.mean(abs(gaps - delay) <= 12)
        out[i] = [
            len(indices),
            delay,
            jitter,
            residual,
            enclosed,
            *ratios,
            *shape,
            *score,
            paired,
            coherence,
        ]
    return out


def evidence(p, base, x, q, model):
    if (
        q.shape != (len(p), len(COLUMNS))
        or not np.isfinite(q).all()
        or x.shape != (len(p), len(NAMES))
        or base.shape != p.shape
    ):
        raise ValueError("Invalid template features")
    f = dict(zip(NAMES, x.T, strict=True))
    t = dict(zip(COLUMNS, q.T, strict=True))
    baseline = masks(base, x)["adaptive"]
    eligible = (
        (base == 2)
        & ~baseline
        & (np.minimum(f["before"], f["after"]) > ISOLATION)
        & (t["anchors"] >= 8)
        & (f["agreement"] == 0)
        & (f["b_quality"] >= 0.28)
    )
    risk = np.zeros(len(p))
    risk[eligible] = predict(x[eligible], model)
    # A missing second peak is weak evidence when the lag is unstable.
    timing = (t["coherence"] >= 0.72) & (t["residual"] > 36 + 2 * t["jitter"]) & (t["residual"] < 180)
    # Protect recurrent two-lead morphologies and credible secondary QRS energy.
    support = np.maximum.reduce([t["paired_shape"], t["template_b"], t["shape_b"]])
    repeated = sustained(p, eligible & timing & (risk > 0.8) & (t["energy_b"] < 0.4))
    # For recurring low-amplitude secondary deflections, normalized shape can
    # match a template even on a small residual. Require synchronized flanks.
    weak = (
        repeated
        & (t["enclosed"] == 1)
        & (t["energy_a"] < 0.8)
        & (t["energy_b"] < 0.35)
        & (t["coherence"] >= 0.9)
        & (t["shape_a"] < 0.99)
    )
    return dict(
        baseline=baseline,
        eligible=eligible,
        risk=risk,
        timing=timing,
        support=support,
        energy=t["energy_b"],
        weak=weak,
    )


def exclude(e, rule, mode="combined"):
    if mode not in ("combined", "no_template", "no_timing", "isolated", "strict"):
        raise ValueError("Unknown validation mode")
    threshold, shape, energy = rule
    if mode == "strict":
        threshold, shape, energy = 0.95, 0.75, 0.40
    proposed = e["eligible"] & (e["risk"] >= threshold)
    if mode != "no_timing":
        proposed &= e["timing"]
    if mode != "no_template":
        proposed &= (e["support"] < shape) & (e["energy"] < energy)
    if mode in ("combined", "no_template", "no_timing", "strict"):
        proposed |= e["weak"] & (e["risk"] >= threshold)
    return proposed
