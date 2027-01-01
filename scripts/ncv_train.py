"""Calibrate against per-patient non-V maxima and stress-test single patient exclusion."""

import json
from pathlib import Path
import numpy as np
from scripts.ncv_cache import TARGETS, development, dataset, read, digest
from scripts.ncv_data import FILE
from src.ncv import ROUTES, MODES, score, decide
from src.research import REPORT, save

FLOORS = (1.15, 1.15, 1.35, 1.40)


def sources():
    files = [
        FILE,
        *[Path(f"src/ncv{suffix}.py") for suffix in ("", "_features")],
        *[Path(f"scripts/ncv_{name}.py") for name in ("data", "cache", "train")],
        Path("src/spv.py"),
        Path("src/spv_features.py"),
        Path("src/cmr.py"),
        *[REPORT / (name + ".json") for name in ("spv-frozen", "spv-results", "spv-confirmation")],
    ]
    return {f.as_posix(): digest(f) for f in files}


def split():
    dev = development()
    new = json.loads(FILE.read_text())
    records = new["records"]
    donor = set().union(*(b["patient"] for b in read("pic-frozen")["model"]["banks"]))
    if (
        (set(dev) | donor).intersection(records)
        or len(dev) != 650
        or not set(TARGETS) <= set(dev)
        or len({r["hashes"]["dat"] for r in records.values()}) != len(records)
        or records.keys() != new["screen"].keys()
    ):
        raise ValueError("Invalid patient split")
    return dev, {k: r for k, r in records.items() if not new["screen"][k]["sparse"]}


def controls_by_patient(views, k, good):
    owners, idx = np.unique(k, return_inverse=True)
    controls = {}
    for mode, (raw, valid) in views.items():
        a = np.full((len(owners), len(ROUTES)), -np.inf)
        ix = valid & ~good
        np.maximum.at(a, idx[ix], raw[ix])
        controls[mode] = a
    return owners, controls


def calibrate(controls, keep):
    limits = {}
    for n, a in controls.items():
        if np.isfinite(a[keep]).sum(0).min() < 30:
            raise ValueError("Insufficient independent controls")
        limits[n] = np.maximum(FLOORS, np.ceil(a[keep].max(0) * 100) / 100 + 0.05)
    return limits


def fit(d):
    k = d["patient"]
    good = (d["ref36"] == 2) & (d["ref54"] == 2)
    views = {n: score(d["x"], d["ok"], n) for n in MODES}
    owners, controls = controls_by_patient(views, k, good)
    limits = calibrate(controls, np.ones(len(owners), bool))

    def select(data, thresholds):
        return {n: decide(*data[n], thresholds[n])["active"] for n in MODES}

    def counts(a):
        return dict(
            patients=len(np.unique(k[a])),
            at100=np.bincount(d["ref36"][a], minlength=6),
            at150=np.bincount(d["ref54"][a], minlength=6),
            targets={t: (a & (k == t)).sum() for t in TARGETS},
        )

    full = select(views, limits)
    if any((a & ~good).any() for a in full.values()):
        raise ValueError("Unconfirmed development change")
    # Only removal of a maximum can change a control threshold.
    influential = np.unique(np.concatenate([a.argmax(0) for a in controls.values()]))
    loo = {n: a.copy() for n, a in full.items()}
    for j in influential:
        alt = calibrate(controls, np.arange(len(owners)) != j)
        m = k == owners[j]
        held = select({n: (a[m], b[m]) for n, (a, b) in views.items()}, alt)
        for n in loo:
            loo[n][m] = held[n]
    excluded = calibrate(controls, ~np.isin(owners, TARGETS))
    sensitivity = {
        role: {n: counts(a) for n, a in arms.items()}
        for role, arms in (
            ("full", full),
            ("leave_one_out", loo),
            ("without_targets", select(views, excluded)),
        )
    }
    sensitivity["changed"] = {n: np.sum(loo[n] != full[n]) for n in full}
    return dict(
        routes=ROUTES,
        limits=limits,
        without_target_limits=excluded,
        sensitivity=sensitivity,
        sources=sources(),
    )


if __name__ == "__main__":
    dev, _ = split()
    model = fit(dataset(dev))
    print(model["sensitivity"]["full"], model["sensitivity"]["changed"])
    save(REPORT / "ncv-frozen.json", model)
