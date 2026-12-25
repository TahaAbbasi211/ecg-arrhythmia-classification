"""Frozen multiclass checks on retained S calls only."""

import json
import numpy as np
from scripts.ns_inference import load as load_parent, specialize
from scripts.verify_assets import digest
from src.batch import predict
from src.research import REPORT, RUN
from src.vf_guard import LABELS, accept


def load():
    freeze = json.loads((REPORT / "vf-frozen.json").read_text())
    file = RUN / "vf-model.json"
    if digest(file) != freeze["model"] or digest(REPORT / "ns-frozen.json") != freeze["parent"]:
        raise ValueError("Frozen classifier mismatch")
    parent, models = load_parent()
    tree = json.loads(file.read_text())
    if tree["labels"] != list(LABELS) or tree["feature_count"] != 176:
        raise ValueError("Unexpected specialist")
    return freeze, tree, parent, models


def policies(proposals, p, settings):
    # Rejection means leaving an existing S untouched.
    changed = {"previous": proposals["consensus"], "previous_strict": proposals["strict"]}
    for name, (origin, minimum, limit) in settings.items():
        proposal = np.ones(len(p), bool) if origin == "all" else proposals[origin]
        changed[name] = accept(proposal, p, minimum, limit)
    return changed


def classify(x, bundle):
    freeze, tree, parent, models = bundle
    p = predict(tree, x)[:, :5]
    proposed = {k: v == 0 for k, v in specialize(x[:, :133], parent, models).items()}
    return p, policies(proposed, p, freeze["settings"])
