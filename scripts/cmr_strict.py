"""Recheck decisions with the additional margin and preserve both outcomes."""

import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from scripts.cmr_cache import cached, TARGETS
from scripts.cmr_report import summary, table, read, measure
from scripts.verify_assets import digest
from src.cmr_strict import BUFFER, strict
from src.research import REPORT, save


def audit(row, k, events, cfg):
    if not row["changes"]:
        return row
    d = cached(k)
    p, pred = d["p"], d["pred"]
    (_, after), details = strict((p, pred), d["peaks"], d["x"], d["ok"], cfg)
    selected = details["active"]
    changes = p[pred != after]
    np.testing.assert_equal(changes, events)
    revised = dict(row, changes=changes)
    for t in ("36", "54"):
        before = row[t]["previous"]
        cm = measure(p, d["t"], d["y"], int(t), after)["cm"]
        counts = np.bincount(d["ref" + t][selected], minlength=6)
        delta = counts.copy()
        delta[4] = 0
        check = np.array(before["cm"])
        check[:, 1] -= delta
        check[:, 2] += delta
        np.testing.assert_equal(check, cm)
        revised[t] = dict(
            previous=before, adaptive=dict(cm=cm, calls=[(after == c).sum() for c in (1, 2)])
        )
        revised["audit" + t] = dict(row["audit" + t], accepted=counts)
    return revised


if __name__ == "__main__":
    cfg = read("cmr-frozen")
    records = read("cmr-results")["records"]
    accepted = defaultdict(list)
    with (REPORT / "cmr-events.csv").open(newline="") as stream:
        for e in csv.DictReader(stream):
            if int(e["changed"]) and float(e["margin"]) > BUFFER:
                accepted[e["patient"]].append(int(e["peak_360hz"]))
    revised = {
        role: {k: audit(row, k, accepted[k], cfg) for k, row in rows.items()}
        for role, rows in records.items()
    }
    panels = dict(
        revised, without_targets={k: r for k, r in revised["development"].items() if k not in TARGETS}
    )
    files = [
        Path("src/cmr_strict.py"),
        Path("scripts/cmr_strict.py"),
        REPORT / "cmr-results.json",
        REPORT / "cmr-events.csv",
    ]
    save(
        REPORT / "cmr-strict.json",
        dict(
            sources={f.as_posix(): digest(f) for f in files},
            buffer=BUFFER,
            retained={k: v for k, v in accepted.items() if v},
            groups={role: summary(rows) for role, rows in panels.items()},
        ),
    )
    (REPORT / "cmr-strict-patients.csv").write_text(table(revised), encoding="utf8", newline="")
