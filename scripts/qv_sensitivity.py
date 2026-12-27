"""Repeat matching at 150 ms for every changed record, including possible reassignments."""

import numpy as np
from scripts.dro_report import read
from scripts.evaluate_ds2 import match_peaks_1to1
from scripts.pv_base import events
from scripts.pv_report import performance
from scripts.qv_freeze import annotated, load
from scripts.verify_assets import digest
from src.qrs_validation import evidence
from src.qrs_protection import revised
from src.research import REPORT, save


def matrix(row, keep):
    p, base, t, labels = row["p"][keep], row["base"][keep], row["times"], row["labels"]
    y = np.full(len(p), 5, int)
    for i, j in match_peaks_1to1(t, p, tolerance=54):
        y[i] = labels[j]
    misses = np.bincount(labels, minlength=5)[:4] - np.bincount(y, minlength=6)[:4]
    valid = annotated(p, t) | (y != 5)
    return events(y[valid], base[valid], misses)


def main():
    if read("qv-summary")["records"] != digest(REPORT / "qv-records.json"):
        raise ValueError("Changed archive")
    bank = read("pv-risk")["model"]
    rule = read("qv-frozen")["best"]["rule"]
    results = {}
    for db, records in read("qv-records").items():
        before, after = [], []
        for key in records:
            r = load(db, key)
            e = evidence(r["p"], r["base"], r["x"], r["q"], bank)
            changes = revised(e, r["q"], rule)
            keep = ~e["baseline"]
            a = matrix(r, keep)
            b = matrix(r, keep & ~changes) if changes.any() else a
            before.append(a)
            after.append(b)
        a, b = np.stack(before), np.stack(after)
        stats = dict(
            before=performance(a),
            after=performance(b),
            lost_v=int((b[:, 2, 2] < a[:, 2, 2]).sum()),
            extra_misses=(b[:, :4, 5] - a[:, :4, 5]).sum(0),
            protected_nsf=np.array_equal(a[:, :, [0, 1, 3]], b[:, :, [0, 1, 3]]),
        )
        results[db] = stats
        print(
            db,
            stats["before"]["false_v"],
            stats["after"]["false_v"],
            stats["lost_v"],
            stats["extra_misses"],
            stats["protected_nsf"],
            flush=True,
        )
    save(
        REPORT / "qv-sensitivity.json",
        dict(parent=digest(REPORT / "qv-summary.json"), tolerance=54, cohorts=results),
    )


if __name__ == "__main__":
    main()
