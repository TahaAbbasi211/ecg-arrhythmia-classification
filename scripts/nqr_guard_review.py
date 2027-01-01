"""Review gated ventricular proposals on a single native Icentia lead."""

import argparse
import csv
from pathlib import Path
import numpy as np
from scripts.nqr_review import infer, LABELS, ROUTES
from src.nqr_guard import guarded

HEADER = (
    "peak_360hz",
    "previous",
    "route",
    "width_ratio",
    "ventricular_match",
    "strict",
    "withheld",
    "guarded",
)


def review(signal, fs, person):
    grids, d = infer(signal, fs, person)
    p, pred = guarded(grids, d)
    before = grids["previous"][1]
    strict = grids["strict"][1]
    positions = {j: i for i, j in enumerate(np.flatnonzero(before == 1))}
    for j, peak in enumerate(p):
        i = positions.get(j)
        if i is not None and d["eligible"][i]:
            details = (ROUTES[d["route"][i]], d["width_rel"][i], d["near_v"][i])
        else:
            details = ("", "", "")
        yield (
            int(peak),
            LABELS[before[j]],
            *details,
            LABELS[strict[j]],
            int(strict[j] != pred[j]),
            LABELS[pred[j]],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--lead", required=True)
    parser.add_argument("--patient", required=True)
    parser.add_argument("--fs", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.input.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if (reader.fieldnames or []).count(args.lead) != 1:
            parser.error("Expected one unambiguous lead name")
        signal = np.array([float(row[args.lead]) for row in reader])
    rows = list(review(signal, args.fs, args.patient))
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(HEADER)
        writer.writerows(rows)
