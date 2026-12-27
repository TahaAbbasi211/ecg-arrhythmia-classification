"""Two-lead peak evidence for offline validation of a frozen V timeline at 360 Hz."""

import numpy as np
from scipy.ndimage import uniform_filter1d, median_filter
from src import portable, pipeline

RATE = 360
# Keep candidates within 200 ms of another peak out of the intervention.
ISOLATION = 72
LOCAL = 31
LEAD = (
    "energy",
    "slope",
    "contrast",
    "sharpness",
    "relative",
    "relative_slope",
    "quality",
    "focus",
    "roughness",
)
TIMING = ("before", "after", "local_rr", "short", "long", "split", "recent_density")
DUAL = ("lag", "agreement", "local_agreement", "relative_quality")
PERIODIC = ("a_square", "b_square")
NAMES = (*TIMING, *["a_" + k for k in LEAD], *["b_" + k for k in LEAD], *DUAL, *PERIODIC)


def square_fit(x, p):
    """Best absolute normalized correlation with a 1 Hz square over four cycles.

    Folding followed by a rolling half-cycle sum tests every phase without
    constructing a bank of templates. Avoid allocating entire long recordings.
    """
    count = 4 * RATE
    result = np.zeros(len(p))
    if len(x) < count:
        return result
    for j in range(0, len(p), 512):
        centers = p[j : j + 512]
        start = np.clip(centers - count // 2, 0, len(x) - count)
        frames = x[start[:, None] + np.arange(count)]
        frames -= frames.mean(axis=1, keepdims=True)
        scale = np.sqrt(count * np.sum(frames**2, axis=1))
        folded = frames.reshape(len(start), 4, RATE).sum(1)
        sums = np.cumsum(np.pad(folded, ((0, 0), (1, 0))), axis=1)
        dot = 2 * np.max(abs(sums[:, RATE // 2 :] - sums[:, : -RATE // 2]), axis=1)
        result[j : j + len(start)] = np.divide(dot, scale, out=np.zeros_like(dot), where=scale > 1e-8)
    return np.clip(result, 0, 1)


def local(x):
    return median_filter(x, size=LOCAL, mode="nearest")


def distance(peaks, other):
    if not len(other):
        return np.full(len(peaks), RATE)
    idx = np.searchsorted(other, peaks)
    left = other[np.maximum(idx - 1, 0)]
    right = other[np.minimum(idx, len(other) - 1)]
    return np.minimum(abs(peaks - left), abs(peaks - right))


def lead_features(x, band, p):
    # Local QRS energy, transients and noise on both flanks of each candidate.
    eps = max(np.max(abs(x)) * 1e-10, 1e-12)

    def rms(signal, width):
        return np.sqrt(np.maximum(uniform_filter1d(signal**2, width, mode="nearest"), 0))

    windows = p[:, None] + np.arange(-28, 29)
    env = rms(band, 31)
    energy = env[windows].max(1)
    slope = np.max(np.abs(np.diff(x[windows], axis=1)), axis=1)
    outer = np.column_stack([env[p[:, None] + np.arange(-84, -44)], env[p[:, None] + np.arange(45, 85)]])
    floor = np.median(outer, axis=1)
    contrast = energy / (energy + floor + eps)
    amp = np.ptp(x[windows], axis=1)
    rough = np.diff(x[windows], n=2, axis=1)
    roughness = np.sqrt(np.mean(rough**2, axis=1)) / (slope + eps)
    # Quality is sustained separation from the local background. A flat
    # channel has zero quality. Episodes of high-frequency noise reduce it.
    quality = local(np.clip(2 * contrast - 1, 0, 1) / (1 + roughness))
    focus = energy / (rms(band, 143)[p] + eps)
    return [
        energy,
        slope,
        contrast,
        slope / (amp + eps),
        energy / (local(energy) + eps),
        slope / (local(slope) + eps),
        quality,
        focus,
        roughness,
    ]


def extract(signal, fs, filter_fn=portable.filtfilt):
    """Return original classifiable centers and evidence. No references or labels."""
    signal = np.asarray(signal, float)
    if signal.ndim != 2 or signal.shape[1] != 2:
        raise ValueError("Expected synchronized ECG pair")
    main, det = pipeline._load_sos()
    channels = []
    for raw in signal.T:
        resampled = portable.to_360hz(portable.sanitize_signal(raw, fs), fs)
        x = filter_fn(main, resampled)
        peaks = np.asarray(portable.detect_rpeaks(x, det, filter_fn=filter_fn), int)
        channels.append((x, peaks, resampled))
    x, centers, raw_a = channels[0]
    other, aux, raw_b = channels[1]
    p = centers[1:-1]
    p = p[(p >= pipeline.PRE) & (p + pipeline.POST <= len(x))]
    if not len(p):
        return p, np.empty((0, len(NAMES)))
    ix = np.searchsorted(centers, p)
    before = p - centers[ix - 1]
    after = centers[ix + 1] - p
    med = np.maximum(1, local(before))
    short = np.minimum(before, after)
    long = np.maximum(before, after)
    density = uniform_filter1d((before < 126).astype(float), LOCAL, mode="nearest")
    a = lead_features(x, filter_fn(det, x), p)
    b = lead_features(other, filter_fn(det, other), p)
    lag = distance(p, aux)
    # Widen the match window slightly for longer local cycles.
    support = (lag <= np.clip(0.10 * med, 18, 32)).astype(float)
    agree = uniform_filter1d(support, LOCAL, mode="nearest")
    quality = b[6] / (a[6] + b[6] + 1e-9)
    rows = np.column_stack(
        [
            before,
            after,
            med,
            short / med,
            long / med,
            (before + after) / med,
            density,
            *a,
            *b,
            np.minimum(lag, RATE),
            support,
            agree,
            quality,
            square_fit(raw_a, p),
            square_fit(raw_b, p),
        ]
    )
    if not np.isfinite(rows).all() or np.any(np.diff(p) <= 0):
        raise ValueError("Invalid peak evidence")
    return p, rows


MODES = ("single", "agreement", "dual", "adaptive", "transient", "all_peaks")


def masks(base, x):
    """Classify a completed timeline. True means exclude the detection.

    All evidence comes from synchronized signals. The primary proposal
    uses both leads and a local timing and quality dependent threshold.
    """
    base = np.asarray(base)
    if (
        base.ndim != 1
        or x.shape != (len(base), len(NAMES))
        or not np.isfinite(x).all()
        or not np.isin(base, [0, 1, 2, 3, 4, 6]).all()
    ):
        raise ValueError("Invalid timeline")
    if not len(base):
        return {k: np.zeros(0, bool) for k in MODES}
    f = dict(zip(NAMES, x.T, strict=True))
    isolated = np.minimum(f["before"], f["after"]) > ISOLATION
    v = isolated & (base == 2)
    agree = f["agreement"].astype(bool)
    reliable = f["b_quality"] >= 0.35
    a, b = f["a_square"], f["b_square"]
    joint = np.sqrt(a * b)
    # Synchronous square edges can trigger both detectors. A credible
    # second peak raises the bar, but agreement alone is insufficient.
    stable = abs(f["local_rr"] - RATE / 2) <= 9
    sustained = median_filter(joint, size=7, mode="nearest") >= 0.75
    cutoff = 0.78 + 0.04 * (agree & reliable) - 0.07 * stable - 0.09 * sustained
    pulse = (joint > cutoff) & (np.minimum(a, b) > 0.48)
    # Exploratory asymmetric transient. Do not equate lack of corroboration
    # with an artifact when the other channel has poor local quality.
    transient = (
        (~agree)
        & reliable
        & (f["local_agreement"] >= 0.4)
        & (f["b_contrast"] < 0.70)
        & (f["b_relative_slope"] < 0.25)
        & (f["a_relative_slope"] > 3.0)
        & (f["short"] < 0.85)
        & (f["a_quality"] < 0.6)
    )
    return dict(
        single=v & (a > 0.75),
        agreement=v & ~agree & reliable,
        dual=v & (np.minimum(a, b) > 0.75),
        adaptive=v & pulse,
        transient=v & (pulse | transient),
        all_peaks=isolated & pulse,
    )


def validate(signal, fs, peaks, base, filter_fn=portable.filtfilt):
    """Return a mask aligned to the original research calls. Accept no mismatched timeline."""
    p, x = extract(signal, fs, filter_fn)
    if not np.array_equal(peaks, p):
        raise ValueError("Peaks differ from the original detector grid")
    return ~masks(base, x)["adaptive"]
