"""Bound the reference mix of NPR false S calls without reconstructing individual beats."""

import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import LinearConstraint, milp

from scripts.s_review_report import npr_targets
from scripts.verify_assets import digest
from src.research import REPORT, save

PATIENTS = REPORT / "npr-patients.csv"
RESULTS = REPORT / "npr-results.json"
MANIFEST = Path("configs/npr.json")
OUTPUT = REPORT / "s-target-bounds.json"


def constraints(missed, false, pooled):
    """Allocate off-diagonal N/S/V and extra calls under the reported integer margins."""
    n = len(missed)
    if (
        missed.shape != (n, 3)
        or false.shape != (n, 3)
        or pooled.shape != (4, 3)
        or np.any(pooled.diagonal())
        or any((a < 0).any() or not np.issubdtype(a.dtype, np.integer) for a in (missed, false, pooled))
        or not np.array_equal(false.sum(0), pooled.sum(0))
    ):
        raise ValueError("Invalid confusion margins")
    # Variables are indexed by patient, true source (N/S/V/extra) and predicted class.
    # A missed reference can instead be X, referred or undetected. Those outcomes
    # consume no false-call budget. Extra detections have no reference row cap.
    eye = np.eye(n)
    totals = np.tile(np.eye(12), (1, n))
    by_call = np.kron(eye, np.tile(np.eye(3), (1, 4)))
    by_ref = np.kron(eye, np.kron(np.eye(4)[:3], np.ones(3)))
    exact = np.r_[pooled.ravel(), false.ravel()]
    return [
        LinearConstraint(np.vstack([totals, by_call]), exact, exact),
        LinearConstraint(by_ref, 0, missed.ravel()),
    ]


def bounds(system, selected):
    """Each endpoint is attained separately under these marginal constraints."""
    intervals = {}
    for j, source in ((0, "normal"), (2, "ventricular"), (3, "extra")):
        objective = np.zeros((len(selected), 4, 3))
        objective[selected, j, 1] = 1
        limits = []
        for sign in (1, -1):
            fit = milp(
                sign * objective.ravel(), integrality=1, constraints=system, options={"mip_rel_gap": 0.0}
            )
            if not fit.success:
                raise ValueError("Infeasible or unsolved NPR margins")
            solution = np.rint(fit.x).astype(int)
            if (solution < 0).any() or any(
                (c.A @ solution < c.lb).any() or (c.A @ solution > c.ub).any() for c in system
            ):
                raise ValueError("Inconsistent integer witness")
            limits.append(int(objective.ravel() @ solution))
        intervals[source] = limits
    return intervals


def audit(rows, cm, keys, targets):
    if cm.shape != (6, 7) or cm[3:5].any() or cm[:, 3].any():
        raise ValueError("Expected NPR with no F calls, F references or scored Q")
    support, tp, fp = np.array([[rows[k, label] for label in "NSVF"] for k in keys]).transpose(2, 0, 1)
    if support[:, 3].any() or tp[:, 3].any() or fp[:, 3].any():
        raise ValueError("Unexpected F margins")
    np.testing.assert_array_equal(support.sum(0), cm[:4].sum(1))
    np.testing.assert_array_equal(tp.sum(0), cm.diagonal()[:4])
    pooled = cm[[0, 1, 2, 5], :3].copy()
    np.fill_diagonal(pooled, 0)
    system = constraints((support - tp)[:, :3], fp[:, :3], pooled)
    groups = {k: [k] for k in targets}
    groups["combined"] = list(targets)
    report = {}
    for name, group in groups.items():
        selected = np.isin(keys, group)
        if selected.sum() != len(group) or support[selected, 1].any():
            raise ValueError("Unexpected target membership or S support")
        report[name] = dict(false_s=fp[selected, 1].sum(), **bounds(system, selected))
    return report


def run():
    data = json.loads(RESULTS.read_text())
    for path in (PATIENTS, MANIFEST):
        if digest(path) != data["sources"][path.as_posix()]:
            raise ValueError("NPR provenance mismatch")
    manifest = json.loads(MANIFEST.read_text())
    keys = sorted(manifest["records"])
    targets = npr_targets()
    records = {}
    with PATIENTS.open() as stream:
        calls = [r for r in csv.DictReader(stream) if r["sample"] == "held" and r["arm"] == "verified"]
    for ms in ("100", "150"):
        subset = [r for r in calls if r["tolerance_ms"] == ms]
        rows = {
            (r["patient"], r["class"]): tuple(int(r[f]) for f in ("references", "tp", "fp"))
            for r in subset
        }
        if len(keys) != 40 or len(rows) != 4 * len(keys) or len(subset) != len(rows):
            raise ValueError("Incomplete patient table")
        for k in keys:
            counts = manifest["counts"][manifest["records"][k]["segment"]]
            if any(rows[k, label][0] != counts[label] for label in "NSV"):
                raise ValueError("Reference support mismatch")
        cm = np.array(data["groups"]["held"][ms]["verified"]["cm"])
        records[ms] = audit(rows, cm, keys, targets[ms]["targets"])
    paths = [
        PATIENTS,
        RESULTS,
        MANIFEST,
        Path("scripts/s_target_bounds.py"),
        Path("scripts/s_review_report.py"),
    ]
    save(OUTPUT, dict(sources={p.as_posix(): digest(p) for p in paths}, bounds=records))
    print(records)


if __name__ == "__main__":
    run()
