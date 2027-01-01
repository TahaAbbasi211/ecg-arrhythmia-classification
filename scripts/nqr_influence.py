"""Audit dependence on each native patient's calibration controls with the design held fixed."""

from pathlib import Path
import numpy as np
from scripts.dro_report import read
from scripts.nqr_cache import dataset
from scripts.verify_assets import digest
from src.nqr import evidence, ROUTES
from src.research import REPORT, save


def sources():
    files = [Path("scripts/nqr_influence.py"), REPORT / "nqr-frozen.json", REPORT / "nqr-results.json"]
    return {f.as_posix(): digest(f) for f in files}


def audit(d, cfg):
    gates, scores, _ = evidence(d["x"], d["ok"], cfg["model"]["full"])
    confirmed = (d["ref36"] == 2) & (d["ref54"] == 2)
    original = (gates & (scores > np.asarray(cfg["limits"]) + 0.025)).any(axis=1)
    records = {}
    for k in np.unique(d["patient"][gates.any(axis=1)]):
        held = d["patient"] == k
        selected = np.zeros(len(held), bool)
        limits = {}
        for j, name in enumerate(ROUTES):
            controls = ~held & gates[:, j] & ~confirmed
            if not controls.any():
                limits[name] = None
                continue
            maximum = scores[controls, j].max()
            limit = max(cfg["floors"][j], np.ceil(1000 * maximum) / 1000 + 0.015) + 0.025
            selected |= held & gates[:, j] & (scores[:, j] > limit)
            limits[name] = limit
        records[k] = dict(
            limits=limits,
            original=int((original & held).sum()),
            retained=int((original & selected).sum()),
            additional=int((selected & ~original).sum()),
            references={t: np.bincount(d[t][selected], minlength=6) for t in ("ref36", "ref54")},
        )
    return records


if __name__ == "__main__":
    save(
        REPORT / "nqr-influence.json",
        dict(sources=sources(), records=audit(dataset(), read("nqr-frozen"))),
    )
