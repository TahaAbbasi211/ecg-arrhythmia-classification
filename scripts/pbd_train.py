"""Fit patient-balanced metric controls and leave-one-patient-out calibration."""

from pathlib import Path
import numpy as np
from scripts.dro_report import read
from scripts.pbd_cache import cache, group
from scripts.piv_cache import tasks, fresh
from scripts.piv_train import protocol as previous
from scripts.verify_assets import digest
from src.pbd import MODES, metric, margins, design, lopo, limits, routes
from src.research import REPORT, save


def protocol():
    source = read("piv-frozen")["protocol"]
    if source != previous():
        raise ValueError("Changed temporal protocol")
    fit = source["fit"]
    cal = source["score"] + source["plans"]["svdb"]["risk"] + source["plans"]["edb"]["risk"]
    people = set(group(r) for r in tasks() + fresh())
    other = sorted(people - set(fit + cal + ["svdb-852"]))
    if len(set(fit + cal + ["svdb-852"])) != len(fit + cal) + 1 or any(
        k.startswith("ltstdb-") for k in fit + cal
    ):
        raise ValueError("Patient leakage")
    files = [
        REPORT / (n + ".json") for n in ("piv-frozen", "piv-guard", "piv-records", "piv-sensitivity")
    ]
    files += [
        Path(p)
        for p in (
            "src/pbd.py",
            "scripts/pbd_train.py",
            "scripts/pbd_cache.py",
            "src/piv_guard.py",
            "scripts/piv_train.py",
        )
    ]
    return dict(fit=fit, calibration=cal, held=other, sources={p.as_posix(): digest(p) for p in files})


def collect(items, refit=False):
    rows = []
    for item in items:
        with np.load(cache(*item, refit)) as a:
            idx = a["idx"]
            if len(idx):
                rows.append(
                    (a["x"], a["prob"], a["vote"], a["y"][idx], np.repeat(group(item), len(idx)))
                )
    return [np.concatenate(v) for v in zip(*rows, strict=True)]


def train():
    info = protocol()
    population = tasks() + fresh()
    x, _, _, y, u = collect([r for r in population if group(r) in info["fit"]])
    test, p, v, labels, people = collect([r for r in population if group(r) in info["calibration"]])
    print("bank", len(y), len(set(u)), "calibration", len(labels), len(set(people)), flush=True)
    models = {}
    for mode in MODES:
        model = metric(x, y, u, mode)
        h = margins(test, model)
        a = design(p, h, v)
        folds, q = lopo(a, labels, people)
        r = routes(test, v, h)
        limit = limits(q, r, labels)
        models[mode] = dict(metric=model, folds=folds, limit=limit)
        print(mode, model["training"]["worst"], limit, flush=True)
        for j in (1, 2, 3):
            use = (r == j) & (q > limit[j])
            print(
                j,
                np.bincount(labels[r == j], minlength=3),
                np.bincount(labels[use], minlength=3),
                len(set(people[use])),
                flush=True,
            )
    return dict(protocol=info, models=models)


if __name__ == "__main__":
    save(REPORT / "pbd-frozen.json", train())
