"""Assess sensitivity to removing one SVDB patient from the score comparison."""

from pathlib import Path
import numpy as np
from scripts.mve_cache import cache, group
from scripts.mve_report import cohorts, settings
from scripts.mar_calibration import evaluate as calibration
from scripts.verify_assets import digest
from src.mve_consensus import evaluate
from src.research import REPORT, save

OPTIONS = ("previous", "stacked", "mean")


def leave_one_out(y, u, scores):
    """Select the lowest patient-average Brier score without the evaluated patient."""
    people, ids, count = np.unique(u, return_counts=True, return_inverse=True)
    if len(people) < 3 or scores.shape != (len(y), len(OPTIONS)) or len(u) != len(y):
        raise ValueError("Invalid patient comparison")
    risk = np.stack([np.bincount(ids, weights=(s - (y == 1)) ** 2) / count for s in scores.T], axis=1)
    choice = np.array([risk[people != name].mean(0).argmin() for name in people])
    selected = scores[np.arange(len(y)), choice[ids]]
    differences = risk[:, 2] - risk[:, 0]
    return selected, dict(
        choices={name: OPTIONS[i] for name, i in zip(people.tolist(), choice, strict=True)},
        brier_by_patient=dict(zip(people.tolist(), risk, strict=True)),
        mean_delta_after_removal=(differences.sum() - differences) / (len(people) - 1),
    )


def run():
    model = settings()[0]
    rows = []
    for item in cohorts()["svdb"]:
        with np.load(cache(*item)) as f:
            a = dict(f)
        use = a["prob"] >= 0
        if not use.any():
            continue
        name = group(item)
        _, result = evaluate(a, name, model)
        rows.append(
            (
                a["y"][a["idx"][use]],
                np.repeat(name, use.sum()),
                np.column_stack((a["prob"], result["stacked"], result["mean"]))[use],
            )
        )
    y, u, scores = [np.concatenate(v) for v in zip(*rows, strict=True)]
    q, info = leave_one_out(y, u, scores)
    return dict(**info, metrics=calibration(y, u, dict(previous=scores[:, 0], selected=q)))


if __name__ == "__main__":
    paths = [Path("scripts/mve_sensitivity.py"), REPORT / "mve-summary.json", REPORT / "mve-frozen.json"]
    save(
        REPORT / "mve-sensitivity.json", dict(**run(), sources={p.as_posix(): digest(p) for p in paths})
    )
