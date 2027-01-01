"""Freeze the development model, validate patient exclusions and quantify sensitivity."""

import json
from pathlib import Path
import numpy as np
from scripts.hbm_data import FILE
from scripts.hbm_cache import previous, TARGETS, dataset, read
from scripts.verify_assets import digest
from src.hbm import scores, GROUPS
from src.hbm_calibration import statistics, calibrate, apply
from src.research import REPORT, save

ANCHORS = (0.5, 1.20, 0.60, 0.60)


def sources():
    files = [
        FILE,
        *[Path(f"src/{name}.py") for name in ("hbm", "hbm_features", "hbm_calibration", "pic", "cmr")],
        *[Path(f"scripts/hbm_{name}.py") for name in ("cache", "train", "data")],
        *[
            REPORT / (name + ".json")
            for name in ("pic-frozen", "pic-results", "pic-replication", "cmr-frozen", "cmr-extension")
        ],
    ]
    return {p.as_posix(): digest(p) for p in files}


def split():
    dev = previous()
    group = json.loads(FILE.read_text())
    records = group["records"]
    hashes = [r["hashes"]["dat"] for r in records.values()]
    donors = set().union(*(b["patient"] for b in read("pic-frozen")["model"]["banks"]))
    if (
        len(dev) != 534
        or not set(TARGETS) <= set(dev)
        or (set(dev) | donors).intersection(records)
        or len(hashes) != len(set(hashes))
        or records.keys() != group["screen"].keys()
    ):
        raise ValueError("Invalid patient reservation")
    return dev, {k: r for k, r in records.items() if not group["screen"][k]["sparse"]}


def counts(d, active):
    return dict(
        patients=len(np.unique(d["patient"][active])),
        at100=np.bincount(d["ref36"][active], minlength=6),
        at150=np.bincount(d["ref54"][active], minlength=6),
        targets={k: int((active & (d["patient"] == k)).sum()) for k in TARGETS},
    )


def fit(d, mode="multi"):
    raw, valid = scores(d["x"], d["ok"] & d[mode + "_ok"], d[mode])
    good = (d["ref36"] == 2) & (d["ref54"] == 2)
    keys, control, n, e = statistics(raw, valid, good, d["patient"])
    trials, errors = n.sum(0), e.sum(0)

    def refit(skip):
        return calibrate(control[~skip], trials - n[skip].sum(0), errors - e[skip].sum(0), ANCHORS)

    cfg = refit(np.zeros(len(keys), bool))
    held = refit(np.isin(keys, TARGETS))

    def select(model):
        return apply(raw, valid, model)["active"]

    primary = select(cfg)
    left = np.zeros(len(primary), bool)
    shifts = []
    effective = []
    unanimous = primary.copy()
    union = primary.copy()

    def boundary(model):
        return model["thresholds"][:, None] + 0.45 * model["upper"]

    # Only eligible patients can affect the fitted limits.
    for j, k in enumerate(keys):
        if not n[j].any() and not np.isfinite(control[j]).any():
            continue
        alt = refit(np.arange(len(keys)) == j)
        m = d["patient"] == k
        alternate = select(alt)
        left[m] = alternate[m]
        unanimous &= alternate
        union |= alternate
        shifts.append(abs(alt["thresholds"] - cfg["thresholds"]))
        effective.append(abs(boundary(alt) - boundary(cfg)).max(1))
    ordered = np.sort(control, axis=0)
    sensitivity = dict(
        primary=counts(d, primary),
        loo=counts(d, left),
        changed=int((left != primary).sum()),
        always=counts(d, unanimous),
        ever=counts(d, union),
        max_effective_shift=np.max(effective, axis=0),
        max_untrimmed_shift=ordered[-1] - ordered[-2],
        max_threshold_shift=np.max(shifts, axis=0),
        without_targets=counts(d, select(held)),
        without_targets_limits=held["thresholds"],
    )
    print(mode, sensitivity, flush=True)
    return dict(cfg, groups=GROUPS, sensitivity=sensitivity)


if __name__ == "__main__":
    dev, _ = split()
    d = dataset(dev)
    save(REPORT / "hbm-frozen.json", dict(sources=sources(), multi=fit(d), single=fit(d, "single")))
