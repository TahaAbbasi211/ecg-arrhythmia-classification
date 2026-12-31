"""Audit adaptive patient-level fusion from one physical ECG lead without references."""

import argparse
import csv
from pathlib import Path
import numpy as np
from scripts.dro_report import read
from scripts.lav_review import extract_features, LABELS
from scripts.arf_cache import residual
from src.arf import policy, FIELDS, ROUTES

HEADER = ("peak_360hz", "previous", *FIELDS, "eligible", "route", "adaptive")


def review(signal, fs, person):
    frozen = read("arf-frozen")
    grid, data, _ = extract_features(signal, fs, person)
    grids, d = policy(*residual(grid, data), frozen)
    previous = grids["previous"][1]
    by_index = {j: i for i, j in enumerate(np.flatnonzero(previous == 1))}
    for j, (peak, label) in enumerate(zip(*grids["adaptive"], strict=True)):
        i = by_index.get(j)
        if i is None:
            detail = [""] * (len(FIELDS) + 2)
        else:
            route = d["route"][i]
            eligible = d["eligible"][i]
            detail = [
                *[
                    d[k][i] if eligible or k not in ("local", "score", "limit", "tail") else ""
                    for k in FIELDS
                ],
                eligible,
                ROUTES[route] if eligible else "",
            ]
        yield peak, LABELS[previous[j]], *detail, LABELS[label]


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
