import hashlib
from pathlib import Path
import json
import os
from math import gcd

import numpy as np

from src import portable
from src.quality import assess
from src.features import build_features
from src.features_v3 import FEATURE_NAMES, extract_recording_features_v3

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL = os.path.join("export", "ecg_model_v3.json")
DEFAULT_CONFIG = os.path.join("export", "ecg_config.json")

TARGET_FS = 360  # sampling rate the model was trained on
PRE, POST = 90, 110  # samples before / after each R-peak
CLASSES = ["N", "S", "V", "F"]

# F (fusion) beats are not predicted: 372 of 414 DS1 training F beats come from a
# single patient (208), and boosting F produced massive false alarms in CV.
# This is the fallback only; the shipped JSON model stores its own
# `decision_weights` ([1.0, 0.25, 0.5, 0.0]) and that value always wins.
DECISION_WEIGHTS = np.array([1.0, 0.25, 0.5, 0.0])

AAMI_MAP = {
    "N": "N",
    "L": "N",
    "R": "N",
    "e": "N",
    "j": "N",
    "A": "S",
    "a": "S",
    "J": "S",
    "S": "S",
    "V": "V",
    "E": "V",
    "F": "F",
    "/": "Q",
    "f": "Q",
    "Q": "Q",
}


def _resolve_path(path):
    """Resolve a path relative to the repo root when it is not found in CWD."""
    if not os.path.isabs(path) and not os.path.exists(path):
        candidate = os.path.join(ROOT, path)
        if os.path.exists(candidate):
            return candidate
    return path


def _load_sos(path=None):
    """Load precomputed SOS filter sections from `export/ecg_config.json` without scipy."""
    resolved = os.path.join(ROOT, DEFAULT_CONFIG) if path is None else _resolve_path(path)
    with open(resolved, encoding="utf-8") as handle:
        cfg = json.load(handle)
    return (
        np.asarray(cfg["sos_main"], dtype=float),
        np.asarray(cfg["sos_det"], dtype=float),
    )


def validate_model(model):
    required = dict(
        kind="hgb",
        schema_version=3,
        feature_names=list(FEATURE_NAMES),
        feature_count=len(FEATURE_NAMES),
        classes=[0, 1, 2],
        n_classes=4,
        decision_weights=DECISION_WEIGHTS.tolist(),
    )
    for key, value in required.items():
        if model.get(key) != value:
            raise ValueError(f"Incompatible v3 {key}")
    if (
        len(model.get("baseline", [])) != 3
        or not np.isfinite(model["baseline"]).all()
        or not model.get("iterations")
    ):
        raise ValueError("Invalid HGB baseline or iterations")
    for trees in model["iterations"]:
        if len(trees) != 3:
            raise ValueError("Expected three trees per iteration")
        for t in trees:
            n = len(t["left"])
            if (
                not n
                or any(len(t[k]) != n for k in ("right", "feature", "threshold", "value"))
                or not np.isfinite([t["threshold"], t["value"]]).all()
            ):
                raise ValueError("Invalid tree arrays")
            for i, (lft, rgt, f) in enumerate(zip(t["left"], t["right"], t["feature"])):
                if not all(type(j) is int for j in (lft, rgt, f)) or (
                    (lft, rgt, f) != (-1, -1, -1)
                    and not (i < lft < n and i < rgt < n and 0 <= f < len(FEATURE_NAMES))
                ):
                    raise ValueError("Invalid tree node")


def load_model(path=None):
    """Load the v3.1 JSON model bundle or a legacy joblib bundle.

    Defaults to `export/ecg_model_v3.json` as the single source of truth so
    inference has no runtime dependency on scikit-learn or joblib. Legacy
    `.joblib` paths (such as `models/ecg_rf_small.joblib`) are still supported.
    """
    path = os.path.join(ROOT, DEFAULT_MODEL) if path is None else _resolve_path(path)
    if str(path).lower().endswith(".json"):
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        validate_model(payload)
        return {
            "kind": payload.get("kind", "hgb"),
            "schema_version": payload.get("schema_version", 3),
            "model": payload,
            "decision_weights": np.asarray(
                payload.get("decision_weights", DECISION_WEIGHTS),
                dtype=float,
            ),
            "feature_count": int(payload.get("feature_count", 84)),
            "classes": list(payload.get("classes", [0, 1, 2])),
            "path": path,
        }
    # Preserve the old call signature without executing a pickle.
    trusted = Path(ROOT) / "models/ecg_rf_small.joblib"
    if Path(path).resolve() != trusted or hashlib.sha256(trusted.read_bytes()).hexdigest() != LEGACY_SHA:
        raise ValueError("Only the original project legacy asset is supported")
    return {
        "model": LegacyForest(),
        "decision_weights": np.array([1.0, 2.0, 1.0, 0.0]),
        "classes": CLASSES,
    }


LEGACY_SHA = "38c15f041ad83fc2fff3d7170206797b338958181316ecacae60523399eb204c"


class LegacyForest:
    n_features_in_ = 57
    classes_ = np.arange(4)

    def __init__(self):
        raw = (Path(ROOT) / "export/ecg_forest.json").read_bytes()
        if (
            hashlib.sha256(raw).hexdigest()
            != "c9109bb35fbf77cf83576b41b7aae3acdb81c5aab6b3dfde5b6a2944c113d28d"
        ):
            raise ValueError("Legacy forest checksum mismatch")
        self.forest = json.loads(raw)
        self.n_estimators = len(self.forest["trees"])

    def predict_proba(self, rows):
        return np.array([portable.forest_predict_proba(self.forest, row) for row in rows])


def bandpass(sig, fs, low=0.5, high=40, order=3):
    from scipy.signal import butter, filtfilt

    b, a = butter(order, [low, high], btype="band", fs=fs)
    return filtfilt(b, a, sig)


def to_360hz(sig, fs):
    """Polyphase resampling with scipy (the non-portable reference path only)."""
    from scipy.signal import resample_poly

    rate = portable.check_sample_rate(fs)
    if abs(rate - TARGET_FS) < 1e-6:
        return sig
    rate = int(round(rate))
    g = gcd(rate, TARGET_FS)
    return resample_poly(sig, TARGET_FS // g, rate // g)


def _empty(sig_f):
    return {
        "signal": sig_f,
        "peaks": np.array([], dtype=int),
        "pred": np.array([], dtype=int),
        "proba": np.zeros((0, 4), dtype=np.float64),
        "scores": np.zeros((0, 4), dtype=np.float64),
        "fs": TARGET_FS,
    }


def _classify(sig_f, peaks, bundle):
    """Cut a beat around every R-peak, build features and predict its class."""
    peaks = np.asarray(peaks)
    if len(peaks) < 3:
        return _empty(sig_f)

    X, rr, used = [], [], []
    for k in range(1, len(peaks) - 1):
        p = int(peaks[k])
        if p - PRE < 0 or p + POST > len(sig_f):
            continue
        X.append(sig_f[p - PRE : p + POST])
        rr.append([int(peaks[k] - peaks[k - 1]), int(peaks[k + 1] - peaks[k])])
        used.append(p)

    if len(X) == 0:
        return _empty(sig_f)

    X = np.asarray(X, dtype=np.float64)
    rr = np.asarray(rr, dtype=np.float64)
    model_obj = bundle.get("model", bundle) if isinstance(bundle, dict) else bundle

    if isinstance(model_obj, dict) and model_obj.get("kind") == "hgb":
        F = extract_recording_features_v3(X, rr, fs=TARGET_FS)
        proba = np.asarray([portable.hgb_predict_proba(model_obj, row) for row in F], dtype=np.float64)
    elif isinstance(model_obj, dict) and "trees" in model_obj:
        F = build_features(X, rr, np.zeros(len(X), dtype=int))
        proba = np.asarray(
            [portable.forest_predict_proba(model_obj, row) for row in F], dtype=np.float64
        )
    else:
        n_in = getattr(model_obj, "n_features_in_", 57)
        if n_in == 84:
            F = extract_recording_features_v3(X, rr, fs=TARGET_FS)
        else:
            F = build_features(X, rr, np.zeros(len(X), dtype=int))
        proba = np.zeros((len(X), 4), dtype=np.float64)
        proba[:, model_obj.classes_] = model_obj.predict_proba(F)

    default_weights = (
        model_obj.get("decision_weights", DECISION_WEIGHTS)
        if isinstance(model_obj, dict)
        else DECISION_WEIGHTS
    )
    if isinstance(bundle, dict):
        weights = bundle.get("decision_weights", bundle.get("weights", default_weights))
    else:
        weights = default_weights
    weights = np.asarray(weights, dtype=np.float64)
    scores = portable.effective_scores(proba, weights)
    pred = (proba * weights).argmax(1)

    return {
        "signal": sig_f,
        "peaks": np.array(used, dtype=int),
        "features": F,
        "pred": pred,
        "proba": proba,
        "scores": scores,
        "fs": TARGET_FS,
    }


def analyze(sig, fs, bundle):
    """Original pipeline: scipy filter + XQRS R-peak detector (wfdb).

    `wfdb` is imported here rather than at module level: it is a development/notebook
    dependency, and `analyze_portable()` (used by Streamlit and mirrored in Dart) has
    to work on a machine that never installed it.
    """
    from wfdb import processing

    rate = portable.check_sample_rate(fs)
    x = portable.sanitize_signal(sig, rate)
    x = to_360hz(x, rate)
    sig_f = bandpass(x, TARGET_FS)
    peaks = np.asarray(processing.xqrs_detect(sig=x, fs=TARGET_FS, verbose=False))
    return _classify(sig_f, peaks, bundle)


_SOS = None


def analyze_portable(sig, fs, bundle):
    """Portable pipeline: filter and R-peak detector use only simple numpy code (src/portable.py).

    Resampling goes through `portable.to_360hz` (linear interpolation + anti-aliasing
    low-pass above 360 Hz) instead of scipy's `resample_poly`, so Streamlit and the
    Android app produce the same numbers for 180, 250, 500 or 1000 Hz input.
    """
    global _SOS
    if _SOS is None:
        _SOS = _load_sos()
    sos_main, sos_det = _SOS

    rate = portable.check_sample_rate(fs)
    if np.size(sig) * TARGET_FS / rate > 10_000_000:
        raise portable.SignalError(
            "Recording too long after resampling. Check sampling rate or split the recording."
        )
    quality = assess(sig, rate)
    sig = portable.sanitize_signal(sig, rate)
    if quality["category"] == "unusable":
        return {**_empty(np.array([])), "quality": quality, "detected_peaks": np.array([], int)}
    sig = portable.to_360hz(sig, rate)
    sig_f = portable.filtfilt(sos_main, sig)
    peaks = portable.detect_rpeaks(sig_f, sos_det)
    return {**_classify(sig_f, peaks, bundle), "quality": quality, "detected_peaks": peaks}
