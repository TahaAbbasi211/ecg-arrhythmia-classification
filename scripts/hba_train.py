"""Fit patient and source effects without the historical test or MGH/MF labels."""

from pathlib import Path
import numpy as np
from scripts.hba_cache import cache, historical, source, group
from scripts.hba_external import external, FILE
from scripts.verify_assets import digest
from src.hba import features, train, evidence
from src.tcr import cutoff
from src.research import REPORT, save


def protocol():
    previous = source()["protocol"]
    roles = {k: previous[k] for k in ("fit", "calibration", "risk", "held", "target")}
    roles["external"] = [group(i) for i in external()]
    ids = sum(roles.values(), [])
    if len(set(ids)) != len(ids) or set(ids) != {group(i) for i in historical() + external()}:
        raise ValueError("Overlapping roles")
    paths = [FILE, REPORT / "tcr-records.json", REPORT / "tcr-frozen.json", REPORT / "tcr-summary.json"]
    paths.extend(
        Path(k)
        for k in (
            "src/tcr_guard.py",
            "src/hba.py",
            "scripts/hba_cache.py",
            "scripts/hba_train.py",
            "scripts/hba_mgh.py",
        )
    )
    return dict(**roles, sources={path.as_posix(): digest(path) for path in paths})


def collect(people):
    rows = []
    for item in historical():
        person = group(item)
        if person not in people:
            continue
        with np.load(cache(*item)) as f:
            if not len(f["idx"]):
                continue
            a = dict(f)
        rows.append((a, person, a["y"][a["idx"]]))
    return rows


def fit():
    split = protocol()
    data = collect(split["calibration"])
    x, y, u = [
        np.concatenate(col)
        for col in zip(
            *[(features(a), labels, np.repeat(name, len(labels))) for a, name, labels in data],
            strict=True,
        )
    ]
    print(len(y), np.bincount(y), len(set(u)))
    models = {name: train(x, y, u, name == "hierarchical") for name in ("flat", "hierarchical")}
    risk = split["risk"]
    observed = []
    for a, person, labels in data + collect(split["fit"] + risk):
        stats = evidence(a, models, person.partition("-")[0])
        score = np.where(stats["lower"] > 0.5, stats["score"], 0.0)
        observed.append((score, labels, np.repeat(person, len(labels))))
    s, y, u = [np.concatenate(col) for col in zip(*observed, strict=True)]
    take = np.isin(u, risk)
    limits = cutoff(risk, u[take], y[take], s[take])
    limits["floor"] = float(s[~take & (y != 1)].max(initial=0.60))
    limits["limit"] = max(limits["floor"], limits["limit"])
    print(models["hierarchical"]["mean"], limits["limit"], np.bincount(y[s > limits["limit"]]))
    return dict(protocol=split, models=models, risk=limits)


if __name__ == "__main__":
    save(REPORT / "hba-frozen.json", fit())
