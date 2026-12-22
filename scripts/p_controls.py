"""Secondary EDB analyses for both prespecified classical controls. No test tuning."""

from pathlib import Path
import tempfile
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits
import wfdb

from scripts.p_classical import estimator
from scripts.p_external import patient_map, prepare
from scripts.s_data import references
from scripts.s_guard import aggregate
from scripts.s_select import counts
from scripts.verify_assets import verify
from src import pipeline
from src.datasets import spec
from src.p_decision import decide, protected_score
from src.p_region import RR_WIDTH
from src.research import REPORT, RUN, save


def fit_controls():
    with np.load(RUN / "p-development.npz") as data:
        y = data["y"]
    with np.load(RUN / "p-context.npz") as ctx:
        features = ctx["f"]
    tr = y < 2
    models = {}
    for name, width in (("rr_tree", RR_WIDTH), ("p_tree", features.shape[1])):
        models[name] = estimator().fit(features[tr, :width], y[tr])
        print("Fitted", name, flush=True)
    return models


def evaluate_controls(handle, models, cfg, choices):
    mapping = patient_map(cfg["records"])
    groups = {name: {} for name in models}
    for key in cfg["records"]:
        centers, scores, f, _ = [np.load(handle, allow_pickle=False) for _ in range(4)]
        base = scores.argmax(1)
        predictions = {}
        for name, model in models.items():
            rule = choices[name]
            prob = model.predict_proba(f[:, : model.n_features_in_])[:, 1]
            guarded = protected_score(scores, prob, f, rule["qrs_floor"])
            predictions[name] = decide(scores, guarded, rule["best"]["setting"])
            np.testing.assert_array_equal(base == 2, predictions[name] == 2)
        ann = wfdb.rdann(str(Path(cfg["path"]) / key), "atr")
        idx = [i for i, s in enumerate(ann.symbol) if s in pipeline.AAMI_MAP]
        a = np.rint(ann.sample[idx] * 360.0 / cfg["fs"]).astype(int)
        labels = np.array(["NSVFQ".index(pipeline.AAMI_MAP[ann.symbol[i]]) for i in idx])
        y, missed = references(centers, a, labels)
        for name, new in predictions.items():
            row = groups[name].setdefault(mapping[key], {})
            for kind, p in (("reference", base), ("candidate", new)):
                for mode, cm in counts(y, p, missed).items():
                    row.setdefault(kind, {}).setdefault(mode, np.zeros_like(cm))
                    row[kind][mode] += cm
    for name, rows in groups.items():
        result = aggregate(rows)
        result.update(
            name=name, setting=choices[name]["best"]["setting"], qrs_floor=choices[name]["qrs_floor"]
        )
        save(REPORT / f"p-edb-{name}.json", result)


if __name__ == "__main__":
    verify()
    cfg = spec("edb")
    choices = json.loads((REPORT / "p-selection.json").read_text())["models"]
    with threadpool_limits(2), tempfile.TemporaryFile() as temp, ThreadPoolExecutor(1) as pool:
        future = pool.submit(fit_controls)
        prepare(temp, cfg, 0)
        evaluate_controls(temp, future.result(), cfg, choices)
