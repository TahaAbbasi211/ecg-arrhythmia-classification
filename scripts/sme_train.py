"""Fit and calibrate specialists on group-disjoint splits before testing."""

from pathlib import Path
import numpy as np
from scripts.sme_data import LOCAL, roles
from scripts.sme_mgh import FILE, FIRST
from scripts.verify_assets import digest
from src.sme import features, fit_experts, predict, calibrate, probabilities
from src.research import REPORT, save


def protocol():
    paths = [
        FILE,
        FIRST,
        REPORT / "hba-frozen.json",
        REPORT / "hba-records.json",
        REPORT / "hba-summary.json",
    ]
    paths.extend(
        Path(k)
        for k in (
            "scripts/sme_mgh.py",
            "scripts/sme_cache.py",
            "scripts/sme_data.py",
            "scripts/sme_train.py",
            "src/sme.py",
            "src/hba_policy.py",
        )
    )
    return dict(**roles(), sources={p.as_posix(): digest(p) for p in paths})


def fit(a):
    split = protocol()
    y, u = a["y"], a["u"]
    if not set(u) <= set(sum([split[k] for k in ("fit", "calibration", "risk", "held", "target")], [])):
        raise ValueError("Unexpected group")
    z = features(a)
    db = np.array([k.partition("-")[0] for k in u])
    train = np.isin(u, split["fit"])
    cal = np.isin(u, split["calibration"])
    for mask in (train, cal, np.isin(u, split["risk"])):
        print(len(set(u[mask])), np.bincount(y[mask]), flush=True)
    experts = fit_experts(z[train], y[train], u[train])
    logits = np.column_stack([predict(z[cal], m) for m in experts])
    calibration = calibrate(logits, y[cal], u[cal], db[cal])
    model = dict(protocol=split, experts=experts, calibration=calibration)
    p = probabilities(z, db, model)
    risk = np.isin(u, split["risk"])
    score = p[:, 3] - p[:, 4]
    maxima = {k: float(score[(u == k) & (y != 1)].max(initial=0)) for k in split["risk"]}
    model["risk"] = dict(maxima=maxima, limit=max(0.70, max(maxima.values())))
    print("risk", model["risk"]["limit"], np.bincount(y[risk & (score > model["risk"]["limit"])]))
    return model, p


if __name__ == "__main__":
    with np.load(LOCAL) as f:
        model, p = fit(dict(f))
    save(REPORT / "sme-frozen.json", model)
    np.save(LOCAL.with_suffix(".npy"), p)
