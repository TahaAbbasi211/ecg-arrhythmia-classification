"""Learn upper bounds for automatic switches from out-of-fold adverse scores."""

from pathlib import Path
import numpy as np
from scripts.dro_report import read
from scripts.regime_train import examples, train
from scripts.verify_assets import digest
from src.regime import evidence
from src.research import REPORT, save


def sources():
    paths = [
        Path("scripts/regime_guard.py"),
        Path("scripts/regime_stress.py"),
        REPORT / "regime-stress.json",
        REPORT / "regime-frozen.json",
    ]
    return {p.as_posix(): digest(p) for p in paths}


def bounds(rows, folds, base):
    maxima = {}
    records = {}
    for fold in folds:
        if set(fold["test"]) & set(fold["threshold_patients"]) or set(records) & set(fold["test"]):
            raise ValueError("Patient leakage")
        model = train(rows, fold["fit"])
        for k, old in fold["test"].items():
            d = rows[k]
            route = d["route"]
            score = evidence(d, model) + d["shift"]
            adverse = d["eligible"] & ((d["truth"] != 0) & (d["truth"] != 4)).any(0)
            maxima[k] = [score[adverse & (route == j)].max(initial=0) for j in range(6)]
            changed = d["eligible"] & (score > np.asarray(fold["limits"])[route])
            for ref, expected in zip(d["truth"], old["adaptive"], strict=True):
                np.testing.assert_equal(np.bincount(ref[changed], minlength=6), expected)
            records[k] = (route, score, changed)
    if set(records) != set(rows):
        raise ValueError("Incomplete patient folds")
    limits = np.maximum(base, np.ceil(np.max(list(maxima.values()), axis=0) * 100) / 100 + 0.02)
    replay = {}
    for k, (route, score, changed) in records.items():
        passed = changed & (score > limits[route])
        replay[k] = [np.bincount(y[passed], minlength=6) for y in rows[k]["truth"]]
    return dict(limits=limits, maxima=maxima, replay=replay)


if __name__ == "__main__":
    rows = dict(examples(read("hvr-frozen")))
    result = bounds(rows, read("regime-stress")["folds"], read("regime-frozen")["limits"])
    print(result["limits"], np.sum(list(result["replay"].values()), 0))
    save(REPORT / "regime-guard.json", dict(sources=sources(), **result))
