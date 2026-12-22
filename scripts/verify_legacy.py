"""Run only with the legacy group, never on supplied files."""

from pathlib import Path
import hashlib
import io
import joblib
import numpy as np
import sklearn
from src.pipeline import LEGACY_SHA, load_model


def original():
    path = Path(__file__).resolve().parents[1] / "models/ecg_rf_small.joblib"
    raw = path.read_bytes()
    if sklearn.__version__ != "1.6.1" or hashlib.sha256(raw).hexdigest() != LEGACY_SHA:
        raise RuntimeError("Requires the pinned legacy group and original project asset")
    return joblib.load(io.BytesIO(raw))


if __name__ == "__main__":
    path = Path("models/ecg_rf_small.joblib")
    ref = original()
    migrated = load_model(path)
    x = np.random.default_rng(42).normal(size=(500, 57))
    np.testing.assert_array_equal(ref["decision_weights"], migrated["decision_weights"])
    np.testing.assert_allclose(
        ref["model"].predict_proba(x), migrated["model"].predict_proba(x), atol=1e-6, rtol=0
    )
    print("Legacy forest parity OK")
