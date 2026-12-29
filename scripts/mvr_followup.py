"""Reconcile earlier failures and evaluate the frozen refinement on a third sample."""

from pathlib import Path
import numpy as np
from scripts.arr_followup import groups as legacy
from scripts.dro_report import read
from scripts.mvr_report import groups as original, score, report, selection, historical
from scripts.mvr_repeat import cohort
from scripts.verify_assets import digest
from src.mvr_consistency import evaluate
from src.mvr_policy import gates, merge
from src.research import REPORT, save


def policies(a, cfg):
    grids, prob = evaluate(a, cfg)
    grids["balanced"] = merge(a, *gates(a["x"], prob)["balanced"])
    return grids, prob


def sources():
    files = [
        Path("src/mvr_consistency.py"),
        Path("scripts/mvr_followup.py"),
        Path("scripts/mvr_repeat.py"),
        Path("configs/mvr-repeat.json"),
        REPORT / "mvr-summary.json",
        REPORT / "mvr-frozen.json",
    ]
    return {f.as_posix(): digest(f) for f in files}


def groups():
    return dict(**original(), repeat=[k for k, r in cohort()["yield"].items() if r["sparse"]])


def compute(sets):
    cfg = read("mvr-frozen")
    old = read("arr-followup")["records"]
    earlier = {k: old[role][k] for role, keys in legacy().items() for k in keys}
    baseline = read("mvr-records")
    keys = {
        **historical(),
        **selection()["records"],
        **selection(True)["records"],
        **cohort()["records"],
    }
    rows = {}
    for role, patients in sets.items():
        rows[role] = {}
        for k in patients:
            row = score(k, role, keys[k], cfg, earlier, policy=policies)
            if role in baseline:
                for t in ("36", "54"):
                    for name in ("before", "balanced"):
                        for field, value in row[t][name].items():
                            np.testing.assert_array_equal(value, baseline[role][k][t][name][field])
            rows[role][k] = row
        print(role, len(patients), flush=True)
    return rows


if __name__ == "__main__":
    rows = compute(groups())
    save(REPORT / "mvr-followup.json", dict(groups=report(rows), records=rows, sources=sources()))
