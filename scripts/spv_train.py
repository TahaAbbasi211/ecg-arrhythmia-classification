"""Calibrate and freeze short-pause decisions on the previous 588 patients."""

from pathlib import Path
import json
import numpy as np
from scripts.spv_cache import TARGETS, development, dataset, read, digest
from scripts.spv_data import FILE
from src.spv import ROUTES, MODES, score, decide
from src.research import REPORT, save

FLOORS = (1.0, 1.20, 1.90, 1.50, 1.10)


def sources():
    files = [
        FILE,
        *[Path(f"src/spv{suffix}.py") for suffix in ("", "_features")],
        *[Path(f"scripts/spv_{name}.py") for name in ("data", "cache", "train")],
        Path("scripts/hbm_review.py"),
        Path("src/cmr.py"),
        *[REPORT / (name + ".json") for name in ("hbm-frozen", "hbm-results", "pic-frozen")],
    ]
    return {f.as_posix(): digest(f) for f in files}


def split():
    dev = development()
    new = json.loads(FILE.read_text())
    records = new["records"]
    donor = set().union(*(b["patient"] for b in read("pic-frozen")["model"]["banks"]))
    if (
        set(dev).intersection(records)
        or donor.intersection(records)
        or len(dev) != 588
        or not set(TARGETS) <= set(dev)
        or len({r["hashes"]["dat"] for r in records.values()}) != len(records)
        or records.keys() != new["screen"].keys()
    ):
        raise ValueError("Invalid patient split")
    return dev, {k: r for k, r in records.items() if not new["screen"][k]["sparse"]}


def maxima(views, patients, confirmed):
    owners, idx = np.unique(patients, return_inverse=True)
    controls = {}
    for mode, (raw, valid) in views.items():
        a = np.full((len(owners), len(ROUTES)), -np.inf)
        ix = valid & ~confirmed
        np.maximum.at(a, idx[ix], raw[ix])
        controls[mode] = a
    return owners, controls


def calibrate(controls, keep):
    result = {}
    for mode, a in controls.items():
        if np.isfinite(a[keep]).sum(0).min() < 30:
            raise ValueError("Insufficient control patients")
        result[mode] = np.maximum(FLOORS, np.ceil(a[keep].max(0) * 100) / 100 + 0.06)
    return result


def fit(d):
    k = d["patient"]
    good = (d["ref36"] == 2) & (d["ref54"] == 2)
    views = {n: score(d[n], d[n + "_ok"]) for n in MODES}
    owners, controls = maxima(views, k, good)
    limits = calibrate(controls, np.ones(len(owners), bool))

    def select(data, thresholds):
        info = decide(data, thresholds, "adaptive")
        return {
            "adaptive": info["active"],
            "aligned": info["aligned_only"],
            **{n: decide(data, thresholds, n)["active"] for n in MODES[1:]},
        }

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
    # Only a patient attaining a maximum can affect a refit.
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
    save(REPORT / "spv-frozen.json", model)
