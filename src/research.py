"""Shared research defaults. The deployed model is read-only."""

import json
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_sample_weight
from src import features_v3
from src.datasets import spec
from scripts import train_v3

CFG = json.loads(Path("configs/baseline.json").read_text())
RUN = Path("runs")
REPORT = Path("docs/research/results")


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False, default=lambda v: v.tolist()), encoding="utf8"
    )


def development():
    train_v3.DATA_DIR = spec("mitdb")["path"]
    beats, y, rr, g, pos = train_v3.load_mitdb_split(train_v3.DS1)
    feats = features_v3.build_features_v3(beats, rr, g)
    if (CFG["schema"], CFG["features"], CFG["window"], CFG["fs"], CFG["passband"]) != (
        3,
        feats.shape[1],
        [90, 110],
        360,
        [0.5, 40],
    ):
        raise ValueError("Unsupported frozen preprocessing or features")
    return feats, y, g, beats, rr, pos


def fit(x, y):
    mask = y < 3
    model = HistGradientBoostingClassifier(**CFG["model"], random_state=CFG["seed"])
    model.fit(x[mask], y[mask], sample_weight=compute_sample_weight("balanced", y[mask]))
    np.testing.assert_array_equal(model.classes_, np.arange(3))
    return model
