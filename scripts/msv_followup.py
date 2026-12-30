"""Evaluate the frozen confirmation rule, including paired replays of earlier patients."""

from pathlib import Path
import numpy as np
from scripts.dro_report import read
from scripts.msv_data import previous, selection
from scripts.msv_repeat import cohort
from scripts.msv_report import score, report, table
from scripts.verify_assets import digest
from src.msv_consensus import consensus
from src.research import REPORT, save


def sources():
    files = [
        Path("configs/msv-repeat.json"),
        Path("scripts/msv_repeat.py"),
        Path("src/msv_consensus.py"),
        Path("scripts/msv_followup.py"),
        REPORT / "msv-results.json",
    ]
    return {f.as_posix(): digest(f) for f in files}


def replay():
    original = read("msv-results")["records"]
    keys = {**previous(), **selection()["records"]}
    rows = {}
    for role, patients in original.items():
        subset = {}
        for k, r in patients.items():
            current = score(k, keys[k], policy=consensus)
            for t in ("36", "54"):
                for name, old in (("previous", "previous"), ("initial", "adaptive")):
                    for field, value in r[t][old].items():
                        np.testing.assert_array_equal(current[t][name][field], value)
            subset[k] = current
        rows[role] = subset
        print(role, len(subset), flush=True)
    return rows


def complete(rows):
    data = cohort()
    prior = {**previous(), **selection()["records"]}
    signals = [r["dat"] for r in [*prior.values(), *data["records"].values()]]
    if (
        len(set(signals)) != len(signals)
        or set(data["records"]) & set(prior)
        or set(data["yield"]) != set(data["records"])
    ):
        raise ValueError("Invalid confirmation cohort")
    rows["confirmation"] = {
        k: score(k, data["records"][k], policy=consensus)
        for k, r in data["yield"].items()
        if r["sparse"]
    }
    groups = {role: report(r) for role, r in rows.items()}
    groups["other_development"] = report({k: r for k, r in rows["development"].items() if k != "p02833"})
    save(REPORT / "msv-followup.json", dict(sources=sources(), groups=groups, records=rows))
    (REPORT / "msv-followup.csv").write_text(table(rows), encoding="utf-8", newline="")


if __name__ == "__main__":
    complete(replay())
