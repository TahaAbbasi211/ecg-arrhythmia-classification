"""Freeze selective logit margins against unsafe events at either tolerance."""

from pathlib import Path
import json
import numpy as np
from scripts.npr_train import BANK, MODEL, sources
from scripts.npr_cache import CACHE, REPORT, digest
from scripts.npr_reserve import FILE
from src.npr import FIELDS
from src.npr_policy import ROUTES, DEST, evidence
from src.research import save

FROZEN = REPORT / "npr-frozen.json"


def validate(model):
    if model["sources"] != sources() or model["bank"] != digest(BANK) or model["fields"] != FIELDS:
        raise ValueError("Incompatible NPR model")


def inputs():
    files = [
        FILE,
        MODEL,
        BANK,
        Path("scripts/npr_calibrate.py"),
        Path("scripts/npr_reserve.py"),
        Path("src/npr_policy.py"),
        Path("src/lqr_policy.py"),
        Path("src/avd.py"),
        REPORT / "pnm-frozen.json",
    ]
    return {p.as_posix(): digest(p) for p in files}


def grid(role):
    with np.load(CACHE / f"grid-{role}.npz") as row:
        if row["version"].item() != digest(MODEL):
            raise ValueError("Outdated development scores")
        return tuple(row[n] for n in ("x", "a", "b", "k", "z"))


def calibrate():
    validate(json.loads(MODEL.read_text()))
    limits = {}
    diagnostics = {}
    for role in ("calibration", "training", "target"):
        x, a, b, k, z = grid(role)
        scores, _, _ = evidence(x, z)
        diagnostics[role] = {}
        for name, c, values in zip(ROUTES, DEST, scores.T, strict=True):
            # For V -> X protect true V. For relabeling, also reject
            # wrong classes and extra peaks. Q and outside have no known truth.
            bad = ((a == 2) | (b == 2)) if c == 4 else ~(np.isin(a, [c, 4, 7]) & np.isin(b, [c, 4, 7]))
            unsafe = np.isfinite(values) & bad
            top = float(values[unsafe].max()) if unsafe.any() else None
            diagnostics[role][name] = dict(
                unsafe_count=unsafe.sum(), patients=len(np.unique(k[unsafe])), maximum=top
            )
            limits[name] = max(limits.get(name, 0.0), 0.0 if top is None else top + 0.15)
    save(FROZEN, dict(limits=limits, diagnostics=diagnostics, sources=inputs()))
    print(limits)


if __name__ == "__main__":
    calibrate()
