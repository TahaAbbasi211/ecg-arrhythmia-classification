"""Rebuild both secondary models from development data as local numeric JSON."""

import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

from scripts.p_controls import fit_controls
from scripts.train_v3 import export_model_json
from scripts.verify_assets import digest, verify
from src import batch
from src.research import REPORT, RUN, save


def binary_model(tree):
    """Express sklearn's single S logit as softmax([0, S]) for the batch reader."""
    np.testing.assert_array_equal(tree.classes_, [0, 1])
    model = export_model_json(tree, "hgb", [1, 1], decimals=18)
    model.update(
        feature_count=tree.n_features_in_,
        n_classes=2,
        baseline=[0.0, float(tree._baseline_prediction[0, 0])],
    )
    zero = dict(feature=[-1], threshold=[0.0], left=[-1], right=[-1], value=[0.0])
    for group in model["iterations"]:
        group.insert(0, zero)
    return model


def export():
    verify()
    baseline = digest(Path("export/ecg_model_v3.json"))
    selection = json.loads((REPORT / "p-selection.json").read_text())["models"]
    manifest = {}
    models = fit_controls()
    with np.load(RUN / "p-context.npz") as data:
        features = data["f"]
    for name, tree in models.items():
        rule = selection[name]
        payload = dict(
            name=name,
            baseline=baseline,
            setting=rule["best"]["setting"],
            qrs_floor=rule["qrs_floor"],
            model=binary_model(tree),
        )
        path = RUN / f"p-{name}.json"
        path.write_text(json.dumps(payload, allow_nan=False, separators=(",", ":")), encoding="utf-8")
        restored = json.loads(path.read_text())["model"]
        x = features[:, : tree.n_features_in_]
        error = 0.0
        for start in range(0, len(x), 8192):
            rows = x[start : start + 8192]
            expected = tree.predict_proba(rows)[:, 1]
            actual = batch.predict(restored, rows)[:, 1]
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
            error = max(error, float(np.max(abs(actual - expected))))
        manifest[name] = dict(
            sha256=digest(path),
            bytes=path.stat().st_size,
            parity_rows=len(x),
            max_abs_error=error,
            baseline=baseline,
        )
        print(name, manifest[name], flush=True)
    save(REPORT / "p-control-exports.json", manifest)


if __name__ == "__main__":
    with threadpool_limits(2):
        export()
