"""Offline loading, peak confirmation and changes to retained S calls only."""

import json
from pathlib import Path
import numpy as np
from scripts.verify_assets import digest
from src.ns_decision import combine, regular_score, revise
from src.ns_rhythm import features, predict
from src.r_verify import confirm
from src.research import REPORT, RUN


def load():
    freeze = json.loads((REPORT / "ns-frozen.json").read_text())
    if freeze["baseline"] != digest(Path("export/ecg_model_v3.json")):
        raise ValueError("Unexpected baseline")
    models = {}
    for name, info in {**freeze["models"], "shape": freeze["peak_filter"]}.items():
        path = RUN / ("r-shape.json" if name == "shape" else f"ns-{name}.json")
        if digest(path) != info["sha256"]:
            raise ValueError("Model checksum mismatch")
        models[name] = json.loads(path.read_text())
    return freeze, models


def specialize(x, freeze, models):
    """Return a new label for each retained S call."""
    scores = combine({name: predict(models[name], x) for name in freeze["models"]})
    scores["regular"] = regular_score(scores["consensus"], x)
    scores["strict"] = scores["consensus"]
    before = np.ones(len(x), dtype=int)
    removed = np.zeros(len(x), dtype=bool)
    return {
        name: revise(before, removed, scores[name], x, setting)
        for name, setting in freeze["settings"].items()
    }


def decisions(values, freeze, models):
    pred = values["scores"].argmax(1)
    z = values["z"]
    # Peak risk is relevant only on baseline S calls.
    ids = pred == 1
    risk = np.zeros(len(pred))
    if ids.any():
        risk[ids] = predict(models["shape"], z[ids])
    remove = confirm(pred, risk, None, z, {"S": freeze["rule"]}, "S")
    results = {"reference": pred}
    selected = ids & ~remove
    if not selected.any():
        return dict(results, **{name: pred.copy() for name in freeze["settings"]}), remove
    x = features(values["f"], z)[selected]
    for name, labels in specialize(x, freeze, models).items():
        new = pred.copy()
        new[selected] = labels
        results[name] = new
    return results, remove
