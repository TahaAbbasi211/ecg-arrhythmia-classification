"""Evaluate the frozen independent cohort with patient-level pairing and exclusions."""

from pathlib import Path
import csv
import numpy as np
from scripts.lqr_cache import REPORT, digest
from src.research import save


def paired(old, new):
    # The input columns are true positives, false positives and V references.
    if not np.array_equal(old[:, 2], new[:, 2]) or np.any(old[:, 2] <= 0):
        raise ValueError("Missing or inconsistent paired V support")

    def metrics(x):
        tp, fp, n = x.T
        return np.column_stack([tp / n, tp / (tp + fp).clip(1)])

    total_old = old.sum(0)
    total_new = new.sum(0)
    delta = metrics(total_new[None, :] - new) - metrics(total_old[None, :] - old)
    rng = np.random.default_rng(42)
    weights = rng.multinomial(len(new), np.full(len(new), 1 / len(new)), size=20000)
    boot = metrics(weights @ new) - metrics(weights @ old)
    gain = new[:, 0] - old[:, 0]
    return dict(
        patients=len(new),
        patients_with_misses=(old[:, 0] < old[:, 2]).sum(),
        helped=(gain > 0).sum(),
        added_fp=(new[:, 1] > old[:, 1]).sum(),
        mean_patient_recall_gain=(gain / old[:, 2]).mean(),
        leave_one_out_min=delta.min(0),
        leave_one_out_max=delta.max(0),
        paired_percentiles=np.percentile(boot, [2.5, 97.5], axis=0),
        without_largest_gain=int(gain.sum() - gain.max()),
    )


def run():
    path = REPORT / "lqr-patients.csv"
    with path.open() as stream:
        d = {
            (r["patient"], r["tolerance_ms"], r["arm"]): [int(r[k]) for k in ("tp", "fp", "references")]
            for r in csv.DictReader(stream)
            if r["sample"] == "independent" and r["class"] == "V"
        }
    keys = sorted({k for k, _, _ in d})
    result = {}
    for ms in ("100", "150"):
        old, new = [np.array([d[k, ms, arm] for k in keys]) for arm in ("previous", "combined")]
        result[ms] = paired(old, new)
    files = [
        path,
        REPORT / "lqr-stages.csv",
        Path("scripts/lqr_failures.py"),
        Path("scripts/lqr_sensitivity.py"),
    ]
    save(
        REPORT / "lqr-sensitivity.json",
        dict(
            sources={p.as_posix(): digest(p) for p in files},
            columns=["recall_gain", "precision_gain"],
            resamples=20000,
            seed=42,
            independent=result,
        ),
    )


if __name__ == "__main__":
    run()
