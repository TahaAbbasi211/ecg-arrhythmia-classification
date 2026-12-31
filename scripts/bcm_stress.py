"""Perturb local timing and retrieval evidence on development candidates."""

from pathlib import Path
import numpy as np
from scripts.bcm_cache import dataset
from scripts.bcm_train import calibrate
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.bcm import evidence
from src.research import REPORT, save


def sources():
    files = [Path("scripts/bcm_stress.py"), REPORT / "bcm-frozen.json"]
    return {f.as_posix(): digest(f) for f in files}


def stress(d, cfg):
    limits = np.asarray(cfg["limits"])

    def selected(row, threshold=limits):
        gate, score, _ = evidence(row)
        return (gate & (score > threshold)).any(axis=1)

    original = selected(d)
    trials = {}
    for feature, step in (
        ("coupling_ratio", 0.01),
        ("margin", 0.025),
        ("level", 0.05),
        ("next_fit", 0.01),
        ("context", 0.025),
    ):
        for sign in (-1, 1):
            values = d[feature] + sign * step
            if feature == "next_fit":
                values = values.clip(-1, 1)
            trials[f"{feature}_{sign:+d}"] = selected(dict(d, **{feature: values}))
    trials["floor_only"] = selected(d, np.asarray(cfg["floors"]))
    # Only the numerical limits are refitted. Route design remains shared.
    held = np.zeros_like(original)
    gates, scores, _ = evidence(d)
    for k in np.unique(d["patient"][gates.any(axis=1)]):
        ix = d["patient"] == k
        fit = calibrate({key: value[~ix] for key, value in d.items()})
        held[ix] = (gates[ix] & (scores[ix] > fit["limits"])).any(axis=1)
    trials["leave_patient_out_limits"] = held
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
    save(REPORT / "bcm-stress.json", stress(dataset(), read("bcm-frozen")))
