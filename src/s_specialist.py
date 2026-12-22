"""Offline N/S second opinion. Keep the existing detector and every V decision."""

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

GUARD = (0.05, 0.95, 0.50)
ROBUST_GUARD = (0.01, 0.95, 0.50)
MODELS = ("linear", "boost", "forest", "extra", "rr_extra", "rr_boost", "local_boost")


EXTENDED = ("rr_wide", "rr_small", "rr_forest")


def _median(x, size):
    # Explicit symmetric padding avoids oversized reflect windows on very short clips.
    if len(x) < size:
        return np.median(
            np.lib.stride_tricks.sliding_window_view(np.pad(x, size // 2, mode="symmetric"), size),
            axis=1,
        )
    return median_filter(x, size)


def context(x):
    """Build timing context from one complete unlabeled recording, in chronological order."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != 84 or not np.isfinite(x).all() or len(x) == 0:
        raise ValueError("Expected a non-empty matrix of 84 finite features")
    prev, nxt = x[:, 0], x[:, 1]
    if min(prev.min(), nxt.min()) <= 0:
        raise ValueError("RR intervals must be positive")
    slow = _median(prev, 7)
    typical = np.median(slow)
    upper = np.quantile(slow, 0.85)
    pair = np.r_[prev[0], prev[:-1]]
    jump = np.abs(prev - pair) / (prev + pair)
    features = [
        prev / typical,
        nxt / typical,
        prev / upper,
        nxt / upper,
        (prev + nxt) / (2 * typical),
        (prev + nxt) / (2 * upper),
        slow / upper,
        x[:, 2] / upper,
        prev / slow,
    ]
    for size in (5, 15, 61):
        center = _median(prev, size)
        dispersion = _median(np.abs(prev - center), size)
        features.extend(
            [
                center / upper,
                dispersion / center,
                uniform_filter1d(jump, size),
                _median(jump, size),
                uniform_filter1d((prev < 0.8 * upper).astype(float), size),
                (prev - center) / np.maximum(dispersion, 0.03 * center),
            ]
        )
    # Compare against preceding and following groups separately near rhythm transitions.
    window = np.lib.stride_tricks.sliding_window_view(np.pad(prev, 8, mode="edge"), 17)
    for side in (window[:, :8], window[:, 9:]):
        med = np.median(side, axis=1)
        features.extend([prev / med, np.median(np.abs(side - med[:, None]), axis=1) / med])
    # Relative position within broader, unfiltered interval distributions.
    for size in (31, 151):
        window = np.lib.stride_tricks.sliding_window_view(np.pad(prev, size // 2, mode="reflect"), size)
        q10, q25, q75, q90 = np.quantile(window, [0.1, 0.25, 0.75, 0.9], axis=1)
        features.extend(
            [
                prev / q75,
                prev / q90,
                q10 / q90,
                q25 / q75,
                (window <= prev[:, None]).mean(axis=1),
                (np.abs(window / prev[:, None] - 1) < 0.05).mean(axis=1),
            ]
        )
    return np.column_stack(features)


def design(name, x, z):
    if name == "local_boost":
        return x
    # Prefer relative intervals and within-record template comparisons to patient signatures.
    timing = np.column_stack((x[:, 3:14], z if name == "rr_wide" else z[:, :31]))
    if name.startswith("rr_"):
        return timing
    return np.column_stack((timing, x[:, 66:75], x[:, [20, 75, 80, 81]]))


def train(name, features, y, seed=42):
    mask = y < 2
    if not np.array_equal(np.unique(y[mask]), [0, 1]):
        raise ValueError("Both N and S are required")
    common = dict(random_state=seed, class_weight="balanced")
    if name == "linear":
        penalty = {"alpha": 10.0} if "alpha" in LogisticRegression().get_params() else {"C": 0.1}
        model = make_pipeline(StandardScaler(), LogisticRegression(**common, **penalty, max_iter=500))
    elif name in ("extra", "rr_extra", "forest", *EXTENDED):
        cls = RandomForestClassifier if name in ("forest", "rr_forest") else ExtraTreesClassifier
        model = cls(
            **common,
            n_estimators=48 if name == "rr_small" else 96,
            min_samples_leaf=20 if name == "rr_small" else 8,
            max_depth=9 if name == "rr_small" else 15,
            n_jobs=3,
        )
    elif name in ("boost", "rr_boost", "local_boost"):
        model = HistGradientBoostingClassifier(
            **common,
            max_iter=100,
            learning_rate=0.08,
            max_leaf_nodes=9,
            min_samples_leaf=35,
            l2_regularization=2,
            early_stopping=False,
        )
    else:
        raise ValueError(name)
    return model.fit(features[mask], y[mask])


def revise(base, scores, threshold):
    base = np.asarray(base)
    scores = np.asarray(scores)
    if base.ndim != 1 or scores.shape != base.shape or not np.isin(base, [0, 1, 2]).all():
        raise ValueError("Invalid prediction array")
    if not 0 < threshold < 1 or not ((scores >= 0) & (scores <= 1)).all():
        raise ValueError("Invalid scores or threshold")
    return np.where(base == 2, 2, scores >= threshold).astype(int)


def stability(x):
    """Downweight rapid irregular alternations. This is a score, not a probability."""
    r = x[:, 0]
    prior = np.r_[r[0], r[:-1]]
    jump = np.abs(r - prior) / (r + prior)
    return 1.0 / (1 + 20 * np.maximum(0.0, _median(jump, 31) - 0.04))


def grouped_features(x, groups, extractor):
    out = None
    for key in np.unique(groups):
        idx = np.flatnonzero(groups == key)
        features = extractor(x[idx])
        if out is None:
            out = np.empty((len(x), *features.shape[1:]))
        out[idx] = features
    return out


def forest_score(payload, name, f):
    """Match the sklearn tree input cast and use full precision splits."""
    x = np.asarray(f, dtype=np.float32)
    nodes = payload[name]
    feature, left, right = nodes[:, [0, 2, 3]].astype(int).T
    threshold = nodes[:, 1]
    result = np.zeros(len(x))
    rows = np.arange(len(x))
    roots = payload[name + "_roots"]
    for root in roots:
        i = np.full(len(x), root, dtype=int)
        for _ in range(16):
            split = feature[i] >= 0
            if not split.any():
                break
            child = np.where(x[rows, np.maximum(feature[i], 0)] <= threshold[i], left[i], right[i])
            i = np.where(split, child, i)
        else:
            raise ValueError("Unexpected tree depth")
        result += nodes[i, 4]
    return result / len(roots)


def rhythm_score(payload, config, x):
    """Research only. Expects the 84 baseline features from a single recording."""
    z = context(x)
    scores = np.mean(
        [forest_score(payload, name, design(name, x, z)) for name in config["models"]], axis=0
    )
    if config["stability"]:
        scores *= stability(x)
    return scores


def predict(payload, config, x, base):
    return revise(base, rhythm_score(payload, config, x), config["threshold"])


def bounded(pred, setting):
    """Original label, original S/(N+S) weighted score and rhythm score."""
    pred = np.asarray(pred)
    if pred.ndim != 2 or pred.shape[1] != 3 or not np.isfinite(pred).all():
        raise ValueError("Expected finite label and score triples")
    labels, base, rhythm = pred.T
    if not np.isin(labels, [0, 1, 2]).all() or not ((pred[:, 1:] >= 0) & (pred[:, 1:] <= 1)).all():
        raise ValueError("Invalid label or score")
    result = labels.astype(int)
    if setting is None:
        return result
    low, high, threshold = setting
    if not (0 < low < 0.5 < high < 1 and 0 < threshold < 1):
        raise ValueError("Invalid operating point")
    # Keep confident original decisions. Require agreement with a minimum
    # original S score before promoting any N to S.
    result[(labels == 0) & (base >= low) & (rhythm >= threshold)] = 1
    result[(labels == 1) & (base <= high) & (rhythm < threshold)] = 0
    return result


def second_opinion(payload, config, x, weighted, setting=GUARD):
    """Apply the nested DS1 decision rule to one recording without modifying original scores."""
    if len(x) != len(weighted):
        raise ValueError("Mismatched beat and score counts")
    if len(x) == 0:
        return np.array([], dtype=int)
    weighted = np.asarray(weighted)
    denom = weighted[:, 0] + weighted[:, 1]
    if np.any(denom <= 0):
        raise ValueError("Expected positive N/S score mass")
    conditional = weighted[:, 1] / denom
    rhythm = rhythm_score(payload, config, x)
    return bounded(np.column_stack((weighted.argmax(1), conditional, rhythm)), setting)
