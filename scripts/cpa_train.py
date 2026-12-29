"""Train donor alignment on fit subjects and thresholds on calibration subjects."""

from pathlib import Path
import numpy as np
from scripts.cpa_data import FILE, manifest
from scripts.cpa_cache import LOCAL, source, group, historical
from scripts.rbf_single import items as controls
from scripts.verify_assets import digest
from src.cpa import train_bank, measure, calibrate, combine
from src.research import REPORT, save


def protocol():
    roles = {k: v for k, v in source()["protocol"].items() if k != "sources"}
    roles["single_control"] = [group(i) for i in controls()]
    records = manifest()
    for arm in ("first", "second"):
        roles[arm] = ["icentia-" + k for k, r in records.items() if r["arm"] == arm]
    people = sum(roles.values(), [])
    if len(people) != len(set(people)) or set(people) - set(roles["first"] + roles["second"]) != {
        group(i) for i in historical()
    }:
        raise ValueError("Changed patient roles")
    if len({r["hashes"]["dat"] for r in records.values()}) != len(records):
        raise ValueError("Duplicate signal")
    paths = [
        FILE,
        REPORT / "rbf-frozen.json",
        REPORT / "rbf-summary.json",
        REPORT / "rbf-followup.json",
        *map(
            Path,
            [
                "scripts/cpa_data.py",
                "scripts/cpa_cache.py",
                "scripts/cpa_train.py",
                "scripts/cpa_external.py",
                "src/cpa.py",
                "src/rbf.py",
                "src/rbf_followup.py",
            ],
        ),
    ]
    return dict(**roles, sources={path.as_posix(): digest(path) for path in paths})


def train(data):
    split = protocol()
    roles = ("fit", "calibration", "risk")
    take = np.isin(data["u"], sum((split[k] for k in roles), []))
    a = {k: z[take] for k, z in data.items()}
    x, y, u, w = [a[k] for k in ("x", "y", "u", "window")]
    fit, cal, risk = [np.isin(u, split[k]) for k in roles]
    bank = train_bank(x[fit], y[fit], u[fit], w[fit])
    d, raw = measure(x, u, w, bank)
    cfg = dict(protocol=split, bank=bank, **calibrate(d[cal], raw[cal], y[cal]))
    masks, stats = combine(a, d, raw, cfg)
    if (y[masks["full"]] != 1).any():
        raise ValueError("Unsafe development changes")
    cfg["development"] = {
        k: dict(
            subjects=len(set(u[j])),
            candidates=int(j.sum()),
            ood=int((j & (stats["ood"] > 1)).sum()),
            moves=np.bincount(y[j & masks["full"]], minlength=6),
        )
        for k, j in zip(roles, (fit, cal, risk), strict=True)
    }
    return cfg


if __name__ == "__main__":
    with np.load(LOCAL) as f:
        cfg = train(dict(f))
    print(cfg["development"], cfg["bounds"])
    save(REPORT / "cpa-frozen.json", cfg)
