"""Offline N/S refinement. All statistics are local to one unlabeled ECG segment."""

import numpy as np
from scipy.stats import rankdata

WINDOWS = (60, 300, 900)
RR = 42


def features(f, z):
    """Use the original detected RR sequence, including the neighbors of suppressed peaks."""
    f, z = np.asarray(f, float), np.asarray(z, float)
    if f.shape != (len(z), 66) or z.shape != (len(z), 54) or not len(z):
        raise ValueError("Expected one nonempty block of 66 and 54 columns")
    if not np.isfinite(f).all() or not np.isfinite(z).all() or (z[:, :2] <= 0).any():
        raise ValueError("Invalid rhythm features")
    prev, nxt, local = z[:, :3].T
    if (local <= 0).any():
        raise ValueError("Invalid local median")
    t = np.cumsum(prev)
    ref = np.quantile(prev, 0.75)
    jump = np.abs(nxt - prev) / (nxt + prev)
    # Typical rhythm is estimated from this segment, without label or model-based anchors.
    lo, mid, hi = np.quantile(prev, [0.1, 0.5, 0.9])
    spread = max(hi - lo, 0.04 * mid)
    out = [
        prev / mid,
        nxt / mid,
        (prev - mid) / spread,
        (nxt - mid) / spread,
        prev / ref,
        nxt / ref,
        (prev + nxt) / (2 * ref),
        prev / hi,
        nxt / hi,
        rankdata(prev) / len(prev),
        rankdata(nxt) / len(prev),
    ]
    pair = np.column_stack((prev, nxt)) / ref
    for step in (0.04, 0.10):
        _, inv, count = np.unique(np.rint(pair / step), axis=0, return_inverse=True, return_counts=True)
        out.append(count[inv.ravel()] / len(prev))
    # Time-weighted extent of the window, beat-weighted summaries within the window.
    raw = np.column_stack(
        (
            prev,
            prev**2,
            jump,
            jump**2,
            prev < 0.8 * local,
            prev < 0.8 * ref,
            jump < 0.05,
            jump > 0.15,
            (prev < 0.8 * local) & (nxt > local),
        )
    )
    prefix = np.vstack((np.zeros(raw.shape[1]), np.cumsum(raw, axis=0)))
    for seconds in WINDOWS:
        a = np.searchsorted(t, t - seconds / 2)
        b = np.searchsorted(t, t + seconds / 2, side="right")
        m = (prefix[b] - prefix[a]) / (b - a)[:, None]
        mu = m[:, 0]
        sd = np.sqrt(np.maximum(0, m[:, 1] - mu**2))
        out.extend(
            [
                prev / mu,
                nxt / mu,
                (prev - mu) / np.maximum(sd, 0.03 * mu),
                sd / mu,
                (nxt - prev) / np.maximum(sd, 0.03 * mu),
                *m[:, 2:].T,
            ]
        )
    # Relative position of P/QRS departures within the same recording.
    morph = []
    for col in (42, 49, 50, 53, 56, 58, 59, 60, 64):
        v = f[:, col]
        center = np.median(v)
        scale = max(np.median(abs(v - center)), 1e-5)
        morph.extend([rankdata(v) / len(v), np.clip((v - center) / scale, -20, 20)])
    return np.column_stack((f[:, :RR], *out, f[:, RR:], *morph)).astype("float32")


WIDTHS = {"short": 42, "long": 91, "adaptive": 133}


def weighted_fit(model, x, y, weights):
    """Keep the same sampled histogram binning path for small folds and the full refit."""
    # sklearn 1.9 switches to sampled quantiles above 200k rows. Uniformly repeat
    # smaller partitions while preserving total weight and leaf size in original beats.
    factor = 200000 // len(y) + 1
    if factor > 1:
        model.set_params(min_samples_leaf=model.min_samples_leaf * factor)
        x = np.repeat(x, factor, axis=0)
        y = np.repeat(y, factor)
        weights = np.repeat(weights / factor, factor)
    return model.fit(x, y, sample_weight=weights)


def fit_model(x, y, subjects):
    from sklearn.ensemble import HistGradientBoostingClassifier

    weights = np.zeros(len(y))
    for label in (0, 1):
        m = y == label
        if not m.any():
            raise ValueError("Missing N or S")
        _, ix, n = np.unique(subjects[m], return_inverse=True, return_counts=True)
        w = 1 / np.sqrt(n[ix])
        weights[m] = 0.5 * len(y) * w / w.sum()
    model = HistGradientBoostingClassifier(
        max_iter=110,
        max_leaf_nodes=12,
        learning_rate=0.08,
        min_samples_leaf=40,
        early_stopping=False,
        random_state=42,
        l2_regularization=2,
    )
    return weighted_fit(model, x, y, weights)


def predict(model, x):
    """Evaluate the exported binary HGB logit."""
    from src.batch import predict as batch_predict

    return batch_predict(model, x[:, : model["feature_count"]])[:, 1]
