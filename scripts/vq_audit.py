"""Explain remaining V-to-S errors without using their labels in the decision."""

import csv
from io import StringIO
import numpy as np
from scripts.dro_report import read
from scripts.vq_development import sample
from src.research import REPORT
from src.vq import evidence


FIELDS = "anchors l r jitter scatter normal_fit amplitude local_amp width v_match v_support".split()


def disposition(d, i, valid, margin):
    if margin[i] > 0:
        return "recovered"
    if valid[i].any():
        return "below_limit"
    # Report one necessary condition that failed. Multiple conditions may fail.
    if not d["safe"][i] or d["anchors"][i] < 30:
        return "quality_or_template"
    if d["v_support"][i] < 2:
        return "insufficient_V_support"
    if d["amplitude"][i] <= 1.22 and d["width"][i] <= 1.15:
        return "neither_tall_nor_wide"
    return "other_gate"


def audit(groups):
    stream = StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["sample", "patient", "peak_360hz", "V_100ms", "V_150ms", "decision", *FIELDS])
    limits = np.asarray(read("vq-frozen")["limits"])
    for name, rows in groups.items():
        for k, r in sorted(rows.items()):
            counts = [r[t]["previous"]["cm"][2][1] for t in ("36", "54")]
            if not any(counts):
                continue
            d = sample(k)
            score, valid, _ = evidence(d)
            margin = np.where(valid, score - limits, -np.inf).max(axis=1)
            truth = np.column_stack([d["ref36"] == 2, d["ref54"] == 2])
            np.testing.assert_equal(truth.sum(axis=0), counts)
            np.testing.assert_equal(d["peaks"][margin > 0], [e[0] for e in r["events"]])
            for i in np.flatnonzero(truth.any(axis=1)):
                writer.writerow(
                    [
                        name,
                        k,
                        d["peaks"][i],
                        *truth[i].astype(int),
                        disposition(d, i, valid, margin),
                        *[round(float(d[f][i]), 6) for f in FIELDS],
                    ]
                )
    return stream.getvalue()


if __name__ == "__main__":
    groups = dict(read("vq-results")["records"], replication=read("vq-repeat")["records"])
    (REPORT / "vq-opportunities.csv").write_text(audit(groups), encoding="utf8", newline="")
