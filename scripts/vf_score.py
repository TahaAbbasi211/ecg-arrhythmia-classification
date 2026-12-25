"""Audit pooled and per-unit regression, including each reason to preserve an S call."""

import numpy as np
from sklearn.metrics import average_precision_score
from scripts.ns_evaluate import total
from scripts.ns_report import audit
from src.vf_guard import LABELS


def recognition(y, p):
    use = y != 4
    truth = np.where(y[use] == 5, 4, y[use])
    pred = p[use].argmax(1)
    cm = np.bincount(5 * truth + pred, minlength=25).reshape(5, 5)
    ap = {}
    for i, k in enumerate(LABELS):
        target = truth == i
        if target.any() and not target.all():
            ap[k] = average_precision_score(target, p[use, i])
    return dict(cm=cm, average_precision=ap)


def evaluate(keys, before, unit, y, p, changes):
    if len(set(keys)) != len(keys) or not set(unit) <= set(keys) or len(y) != len(unit):
        raise ValueError("Invalid group assignments")
    truth = [0, 1, 2, 3, 5]
    ids = [unit == key for key in keys]

    def by_truth(selected):
        return np.array([np.bincount(y[m & selected], minlength=6) for m in ids])

    np.testing.assert_array_equal(by_truth(np.ones(len(y), bool))[:, truth], before[:, :, 1])
    result = dict(keys=keys, reference=total(before), retained_S=recognition(y, p), policies={})
    for name, change in changes.items():
        counts = by_truth(change)
        delta = counts[:, truth]
        after = before.copy()
        after[:, :, 1] -= delta
        after[:, :, 0] += delta
        report = audit(keys, before, after)
        report.update(
            cm=after.sum(0),
            matched=total(after)["matched"],
            by_unit={key: row for key, row in zip(keys, counts, strict=True) if row.any()},
            changes_nsvfqx=counts.sum(0),
        )
        report["passed"] = not report["failed"] and not report["losses"]
        result["policies"][name] = report
        print(
            name,
            counts.sum(0),
            round(report["full"]["S_precision"] * 100, 4),
            report["failed"],
            list(report["losses"]),
            flush=True,
        )
    return result
