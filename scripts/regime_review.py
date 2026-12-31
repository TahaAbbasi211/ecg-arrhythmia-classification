"""Audit episode-level rhythm decisions on a single physical lead, with no labels at inference."""

import argparse
import csv
from pathlib import Path
import numpy as np
from scripts.dro_report import read
from scripts.hvr_review import extract_features, LABELS
from src.regime import policy, FIELDS

HEADER = ("peak_360hz", "previous", *FIELDS, "eligible", "route", "review", "adaptive")


def review(signal, fs, person):
    frozen = read("regime-frozen")
    original = np.asarray(frozen["limits"])
    limits = np.asarray(read("regime-guard")["limits"])
    if limits.shape != original.shape or (limits < original).any():
        raise ValueError("Invalid episode guard")
    frozen["limits"] = limits
    grids, d = policy(extract_features(signal, fs, person), frozen)
    previous = grids["previous"][1]
    by_index = {j: i for i, j in enumerate(np.flatnonzero(previous == 1))}
    for j, (peak, label) in enumerate(zip(*grids["adaptive"], strict=True)):
        i = by_index.get(j)
        if i is None:
            detail = [""] * (len(FIELDS) + 3)
        else:
            route = d["route"][i]
            review_needed = (
                d["eligible"][i] and label == 1 and d["score"][i] > original[route] - d["shift"][i]
            )
            detail = [*[d[k][i] for k in FIELDS], d["eligible"][i], route, review_needed]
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
