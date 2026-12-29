"""Patient coverage across layers and influence of small residual candidate counts."""

from pathlib import Path
import numpy as np
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.research import REPORT, save


def influence(row):
    counts = np.asarray(row["counts"])
    data = row["patient_metrics"]
    output = {}
    for mode in ("adaptive", "mixed", "quarter"):
        delta = np.asarray(data[mode]) - np.asarray(data["previous"])
        stats = {}
        for minimum in (1, 10, 50, 100):
            mask = counts >= minimum
            if mask.sum() < 2:
                continue
            values = delta[mask][:, [0, 2]]
            leave_out = (values.sum(0) - values) / (len(values) - 1)
            stats[str(minimum)] = dict(
                groups=int(mask.sum()),
                candidates=int(counts[mask].sum()),
                improved=(values < 0).sum(0),
                mean=values.mean(0),
                minimum_after_removal=leave_out.min(0),
                maximum_after_removal=leave_out.max(0),
            )
        output[mode] = stats
    return output


def compare(previous, current):
    before = previous["groups"]["held"]["36"]
    after = current["groups"]["held"]["36"]
    if before["subjects"] != after["subjects"] or before["full"]["s_as_v"] != after["before"]["s_as_v"]:
        raise ValueError("Incompatible historical groups")
    prior = before["beneficiaries"]
    new = after["beneficiaries"]
    coverage = {key: [prior.get(key, 0), new.get(key, 0)] for key in sorted(set(prior) | set(new))}
    return dict(
        coverage=coverage,
        columns=["delta_brier", "delta_patient_ece"],
        groups={
            name: influence(current["reliability"][name])
            for name in ("held", "svdb", "ltstdb", "without_largest")
        },
    )


if __name__ == "__main__":
    paths = [
        Path("scripts/tcr_sensitivity.py"),
        REPORT / "tcr-summary.json",
        REPORT / "mve-summary.json",
    ]
    save(
        REPORT / "tcr-sensitivity.json",
        dict(
            **compare(read("mve-summary"), read("tcr-summary")),
            sources={path.as_posix(): digest(path) for path in paths},
        ),
    )
