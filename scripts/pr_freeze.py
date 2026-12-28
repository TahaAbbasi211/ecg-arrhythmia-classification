"""Select recurrence rules and calibrate patient maxima without opening the test labels."""

from pathlib import Path
import numpy as np
from scripts.dro_report import read
from scripts.pr_cache import path
from scripts.pv_cache import cache_file
from scripts.pv_base import DEV, HOLD, CONTROLS
from scripts.pv_replication import REPEAT
from scripts.qv_cache import keys
from scripts.qv_temporal import RHYTHM
from scripts.verify_assets import digest
from src.research import REPORT, save
from src.p_rhythm import uncertainty


def partition(db, key):
    if db == "edb":
        return "external"
    if db in CONTROLS:
        i = sorted(keys(db)).index(key)
        if db == "mitdb":
            return "fit" if i % 2 == 0 else "calibrate"
        return ("fit", "fit", "calibrate", "external")[i % 4]
    if key in keys(DEV) or key in keys(HOLD):
        return "fit"
    j = sorted(keys(REPEAT)).index(key)
    return "calibrate" if j % 2 == 0 else "external"


def unit(db, key):
    return (db if db in CONTROLS or db == "edb" else "af") + "-" + key


def split():
    out = {s: {} for s in ("fit", "calibrate", "external")}
    for d in read("br-summary")["cohorts"]:
        for k in keys(d):
            out[partition(d, k)].setdefault(d, []).append(k)
    return out


def collect(cohort):
    rows = []
    for db, ids in cohort.items():
        for key in ids:
            with np.load(path(db, key)) as a, np.load(cache_file(db, key)) as r:
                np.testing.assert_array_equal(a["p"], r["p"])
                ix = a["idx"]
                rows.append((a["f"], a["z"], r["y"][ix], np.repeat(unit(db, key), len(ix))))
    return [np.concatenate(v) for v in zip(*rows, strict=True)]


def protocol():
    inputs = [
        REPORT / "br-frozen.json",
        REPORT / "br-summary.json",
        Path("src/beat_protection.py"),
        Path("src/p_rhythm.py"),
        Path("scripts/pr_cache.py"),
        Path("scripts/pr_freeze.py"),
        RHYTHM.manifest,
    ]
    return dict(
        sources={p.as_posix(): digest(p) for p in inputs},
        groups=split(),
        prospective=RHYTHM.name,
        ids=keys(RHYTHM.name),
        tolerances=[36, 54],
        safety="No V recall or N/S/F precision, recall or F1 decline in any record",
        coverage="Distinct subjects with a correct V to N or S change versus the QRS comparator",
    )


def ceiling(risk, truth, units, target, cap):
    """Bound the most confident error of each subject with a 10% margin."""
    wrong = (truth != target) & np.isfinite(risk)
    scores = [float(risk[wrong & (units == u)].min()) for u in np.unique(units[wrong])]
    # Include patients with zero eligible errors implicitly at +infinity.
    limit = min(cap, min(scores, default=np.inf) / 1.10)
    limit = np.floor(limit * 100) / 100
    active = risk < limit
    return dict(
        limit=float(limit),
        minimum_errors=sorted(scores),
        active_patients=len(np.unique(units[active])),
        correct=int((active & (truth == target)).sum()),
        wrong=int((active & (truth != target)).sum()),
    )


def select(cfg):
    limits = {"N": 1.1, "S": 0.95}
    stages = {}
    for name in ("fit", "calibrate"):
        cohort = cfg["groups"][name]
        f, z, y, u = collect(cohort)
        details = {}
        for target, label in enumerate("NS"):
            risk = uncertainty(f, z, target)
            details[label] = ceiling(risk, y, u, target, limits[label])
            limits[label] = details[label]["limit"]
        stages[name] = dict(
            subjects=len({unit(d, k) for d, ids in cohort.items() for k in ids}), **details
        )
    return dict(protocol=cfg, limits=limits, stages=stages)


if __name__ == "__main__":
    result = select(protocol())
    print(result["stages"])
    save(REPORT / "pr-frozen.json", result)
