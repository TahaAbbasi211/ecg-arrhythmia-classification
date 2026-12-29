"""Evaluate the S timing veto and preserve the original prototype comparisons."""

from pathlib import Path
import numpy as np
from scripts.dro_report import read
from scripts.pim_confirm import cohort
from scripts.pim_data import manifest
from scripts.pim_patients import table
from scripts.pim_report import evaluate_group, report
from scripts.verify_assets import digest
from src.pim_timing import guarded
from src.research import REPORT, save


def sources():
    files = [
        Path("configs/pim-confirm.json"),
        Path("src/pim_timing.py"),
        Path("scripts/pim_confirm.py"),
        Path("scripts/pim_followup.py"),
        REPORT / "pim-results.json",
    ]
    return {f.as_posix(): digest(f) for f in files}


def replay():
    original = read("pim-results")["records"]
    groups = {}
    for name, fresh in (("development", False), ("held", True)):
        rows = evaluate_group(fresh, policy=guarded)
        for k, r in rows.items():
            for t in ("36", "54"):
                for field, value in original[name][k][t]["adaptive"].items():
                    np.testing.assert_array_equal(r[t]["initial"][field], value)
        groups[name] = rows
    return groups


def complete(groups):
    if set(manifest()["counts"]) & set(cohort()["counts"]):
        raise ValueError("Shared patient in confirmation")
    groups["confirmation"] = evaluate_group(True, policy=guarded, screen=cohort)
    save(
        REPORT / "pim-followup.json",
        dict(sources=sources(), groups={k: report(rows) for k, rows in groups.items()}, records=groups),
    )
    (REPORT / "pim-followup.csv").write_text(table(groups), encoding="utf-8", newline="")


if __name__ == "__main__":
    complete(replay())
