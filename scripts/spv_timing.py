"""Post-hoc timing audit using neighboring reference annotations only after predictions are fixed."""

import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from scripts.evaluate_ds2 import match_peaks_1to1
from scripts.spv_cache import load, digest
from src.research import REPORT, save


def intervals(t, y, j):
    if j <= 0 or j + 1 >= len(t) or y[j] != 2 or y[j - 1] >= 4 or y[j + 1] >= 4:
        return None
    rr = np.diff(t) / 360
    # Use only consecutive annotated N-N intervals. Do not bridge Q or long gaps.
    near = np.abs(np.arange(len(rr)) - j) <= 40
    valid = near & (y[:-1] == 0) & (y[1:] == 0) & (rr > 0.25) & (rr < 2)
    if valid.sum() < 8 or not ((rr[j - 1 : j + 1] > 0.2) & (rr[j - 1 : j + 1] < 2)).all():
        return None
    local = np.median(rr[valid])
    first, following = rr[j - 1 : j + 1] / local
    return dict(
        anchors=valid.sum(),
        median_seconds=local,
        coupling=first,
        following=following,
        cycle=first + following,
        short=following <= 0.85,
        short_cycle=first + following < 1.90,
    )


def assess(rows):
    by_patient = defaultdict(list)
    for row in rows:
        if int(row["changed"]):
            by_patient[row["patient"]].append(row)
    events = []
    for k, calls in sorted(by_patient.items()):
        d = load(k)
        matches = [dict(match_peaks_1to1(d["t"], d["p"], tolerance=t)) for t in (36, 54)]
        for row in calls:
            peak = int(row["peak_360hz"])
            i = np.searchsorted(d["p"], peak)
            if d["p"][i] != peak:
                raise ValueError("Missing predicted beat")
            j = matches[0].get(i)
            verified = j is not None and j == matches[1].get(i) and d["y"][j] == 2
            events.append(
                dict(
                    patient=k,
                    peak=peak,
                    verified=bool(verified),
                    reference_offset_ms=(d["t"][j] - peak) / 0.36 if verified else None,
                    timing=intervals(d["t"], d["y"], j) if verified else None,
                )
            )
    valid = [e["timing"] for e in events if e["timing"] is not None]
    return dict(
        changes=len(events),
        confirmed=sum(e["verified"] for e in events),
        assessed=len(valid),
        short=sum(t["short"] for t in valid),
        short_cycle=sum(t["short_cycle"] for t in valid),
        events=events,
    )


if __name__ == "__main__":
    groups = defaultdict(list)
    files = [Path("scripts/spv_timing.py"), Path("scripts/evaluate_ds2.py")]
    for name in ("spv", "spv-confirmation"):
        path = REPORT / f"{name}-events.csv"
        files.append(path)
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                groups[row["sample"]].append(row)
    save(
        REPORT / "spv-timing.json",
        dict(
            sources={p.as_posix(): digest(p) for p in files},
            groups={n: assess(rows) for n, rows in groups.items()},
        ),
    )
