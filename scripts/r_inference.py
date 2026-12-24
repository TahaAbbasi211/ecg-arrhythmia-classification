"""Frozen peak confirmation and optional previous N/S controls."""

import json
from pathlib import Path
import numpy as np
from scripts.verify_assets import digest
from src import batch
from src.p_decision import decide, protected_score
from src.r_verify import confirm
from src.research import REPORT, RUN


def load():
    freeze = json.loads((REPORT / "r-frozen.json").read_text())
    if freeze["baseline"] != digest(Path("export/ecg_model_v3.json")):
        raise ValueError("The baseline changed")
    models = {}
    for section, prefix in (("models", "r"), ("controls", "p")):
        for name, info in freeze[section].items():
            path = RUN / f"{prefix}-{name}.json"
            if digest(path) != info["sha256"]:
                raise ValueError(f"Unverified {name}")
            models[name] = json.loads(path.read_text())
    return freeze, models


def decisions(values, freeze, models):
    scores, z, f = (values[k] for k in ("scores", "z", "f"))
    predictions = {"base": scores.argmax(1)}
    for name in freeze["controls"]:
        entry = models[name]
        model = entry["model"]
        p = batch.predict(model, f[:, : model["feature_count"]])[:, 1]
        q = protected_score(scores, p, f, entry["qrs_floor"])
        predictions[name] = decide(scores, q, entry["setting"])
        np.testing.assert_array_equal(predictions[name] == 2, predictions["base"] == 2)
    risks = {
        key: batch.predict(models[key], z[:, : models[key]["feature_count"]])[:, 1]
        for key in ("shape", "timing")
    }
    output = {}
    for name, pred in predictions.items():
        for mode in ("none", "S", "all"):
            mask = confirm(pred, risks["shape"], risks["timing"], z, freeze["rules"], mode)
            if mode == "S" and (pred[mask] != 1).any():
                raise ValueError("N or V decision removed")
            output[f"{name}-{mode}"] = (pred, mask)
    return output
