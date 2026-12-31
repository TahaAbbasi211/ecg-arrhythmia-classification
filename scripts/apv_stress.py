"""Perturb local timing and retrieval evidence on development candidates."""

from pathlib import Path
import numpy as np
from scripts.apv_cache import dataset
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.apv import evidence
from src.research import REPORT, save


def sources():
    files = [Path("scripts/apv_stress.py"), REPORT / "apv-frozen.json"]
    return {f.as_posix(): digest(f) for f in files}


def stress(d, cfg):
    limits = np.asarray(cfg["limits"])

    def selected(row, threshold=limits):
        gate, score, _, _ = evidence(row)
        return (gate & (score > threshold)).any(axis=1)

    original = selected(d)
    trials = {}
    for feature, step in (
        ("delay_min", 0.025),
        ("margin", 0.05),
        ("amplitude", 0.05),
        ("agreement", 0.05),
    ):
        for sign in (-1, 1):
            values = d[feature] + sign * step
            if feature == "agreement":
                values = values.clip(0, 1)
            trials[f"{feature}_{sign:+d}"] = selected(dict(d, **{feature: values}))
    trials["floor_only"] = selected(d, np.asarray(cfg["floors"]))
    out = {}
    for key, active in trials.items():
        out[key] = dict(
            retained=int((active & original).sum()),
            additional=int((active & ~original).sum()),
            retained_by_patient={
                k: int((active & original & (d["patient"] == k)).sum())
                for k in np.unique(d["patient"][original])
            },
            references={t: np.bincount(d[t][active], minlength=6) for t in ("ref36", "ref54")},
        )
    return dict(sources=sources(), changes=int(original.sum()), trials=out)


if __name__ == "__main__":
    save(REPORT / "apv-stress.json", stress(dataset(), read("apv-frozen")))
