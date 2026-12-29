"""Fit class-conditional calibration before evaluating two MGH/MF samples."""

from pathlib import Path
import json
import numpy as np
from scripts.ccm_cache import LOCAL, source, items, group, secondary
from scripts.ccm_mgh import manifest, FILE, FIRST
from scripts.sme_mgh import FILE as SECOND
from scripts.verify_assets import digest
from src.ccm import design, fit, logits, calibrate, posterior, risks, limits, LABELS
from src.research import REPORT, save


def protocol():
    old = source()["protocol"]
    roles = {k: old[k] for k in ("fit", "calibration", "risk", "held", "target")}
    roles["replay"] = [group(i) for i in secondary()]
    roles["fresh"] = ["mghdb-" + k for k in manifest()]
    hashes = {v["hashes"]["dat"] for v in manifest().values()}
    prior = {
        r["hashes"]["dat"]
        for path in (FIRST, SECOND)
        for r in json.loads(path.read_text())["records"].values()
    }
    if hashes & prior or len(hashes) != len(roles["fresh"]):
        raise ValueError("Overlapping waveforms")
    people = sum(roles.values(), [])
    if len(people) != len(set(people)) or set(people) - set(roles["fresh"]) != {
        group(i) for i in items()
    }:
        raise ValueError("Changed roles")
    paths = [
        FILE,
        FIRST,
        SECOND,
        REPORT / "sme-records.json",
        REPORT / "sme-summary.json",
        REPORT / "sme-frozen.json",
    ]
    paths.extend(
        Path(k)
        for k in (
            "src/ccm_memory.py",
            "src/ccm.py",
            "scripts/ccm_cache.py",
            "scripts/ccm_train.py",
            "src/sme_policy.py",
            "scripts/ccm_mgh.py",
        )
    )
    return dict(**roles, sources={path.as_posix(): digest(path) for path in paths})


def train(a):
    split = protocol()
    u, y = a["u"], a["y"]
    if not set(u) <= {group(i) for i in items()}:
        raise ValueError("Unexpected group")
    train, cal, risk = [np.isin(u, split[k]) for k in ("fit", "calibration", "risk")]
    for take in (train, cal, risk):
        print(len(set(u[take])), np.bincount(y[take]), flush=True)
    models = {}
    results = {}
    for name in ("plain", "memory"):
        z = design(a, name == "memory")
        model = fit(z[train], y[train], u[train])
        model.update(calibrate(logits(z[cal], model), y[cal], u[cal]))
        p, raw = posterior(z, model)
        stay, change = risks(p)
        benefit = stay - change
        model["risk"] = limits(benefit[risk], y[risk], u[risk], split["risk"])
        print(
            name,
            model["risk"]["limit"],
            np.bincount(y[risk & (benefit > model["risk"]["limit"])]),
            flush=True,
        )
        models[name] = model
        results[name] = p
        results[name + "_raw"] = raw
    return dict(protocol=split, labels=LABELS, models=models), results


if __name__ == "__main__":
    with np.load(LOCAL) as f:
        model, results = train(dict(f))
    save(REPORT / "ccm-frozen.json", model)
    np.savez(LOCAL.with_name("ccm-prob.npz"), **results)
