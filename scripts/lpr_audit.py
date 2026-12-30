"""Audit every changed event, separating unscored calls from true errors."""

import csv
from io import StringIO
import numpy as np
from scripts.dro_report import read
from scripts.lpr_cache import cache
from scripts.qv_freeze import annotated
from scripts.rsn_metrics import align, reference
from src.lpr_isolated import policy
from src.research import REPORT


FIELDS = (
    "recent",
    "future",
    "repeats",
    "agreement",
    "stability",
    "minimum",
    "maximum",
    "gain",
    "support",
)


def labels(p, t, y, tolerance):
    truth = align(p, t, y, tolerance)
    outside = (truth == 5) & ~annotated(p, t)
    return np.where(outside, 4, truth)


def audit(records):
    text = StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(
        [
            "sample",
            "patient",
            "peak_360hz",
            "before",
            "after",
            "route",
            "reference_100ms",
            "reference_150ms",
            *FIELDS,
        ]
    )
    for role, rows in records.items():
        for k, row in sorted(rows.items()):
            with np.load(cache(k)) as data:
                a = dict(data)
            grids, d = policy(a)
            p, before = grids["previous"]
            after = grids["adaptive"][1]
            ix = np.flatnonzero(before != after)
            if len(ix) != row["abstentions"] + row["recoveries"]:
                raise ValueError("Decision count mismatch")
            if not len(ix):
                continue
            t, y = reference(k)
            truth = []
            for tol in (36, 54):
                ref = labels(p, t, y, tol)
                truth.append(ref)
                old, new = [
                    np.array(row[str(tol)][name]["cm"])[:, 1] for name in ("previous", "adaptive")
                ]
                delta = np.bincount(ref[d["recover"]], minlength=6) - np.bincount(
                    ref[d["suppress"]], minlength=6
                )
                delta[4] = 0
                np.testing.assert_equal(delta, new - old)
            for i in ix:
                if d["suppress"][i]:
                    route = "regular" if d["regular"][i] else "borderline"
                else:
                    route = "isolated" if d["extra"][i] else "changed"
                writer.writerow(
                    [
                        role,
                        k,
                        p[i],
                        "NSVFX"[before[i]],
                        "NSVFX"[after[i]],
                        route,
                        *["NSVFQU"[r[i]] for r in truth],
                        *[f"{a[f][i]:.6f}" for f in FIELDS],
                    ]
                )
    return text.getvalue()


if __name__ == "__main__":
    rows = read("lpr-followup")["records"]
    (REPORT / "lpr-events.csv").write_text(audit(rows), encoding="utf-8", newline="")
