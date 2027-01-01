"""Review native Icentia timelines without annotation inputs."""

import argparse
import csv
from pathlib import Path
import numpy as np
from scripts.dro_report import read
from scripts.bcm_review import native, native_features, current, context, LABELS
from src.bcm import policy as prior
from src.cpt_features import extract as direct
from src.cpt import policy as transfer
from src.nqr import policy, FIELDS, ROUTES
from src.nqr_features import extract

HEADER = ("peak_360hz", "previous", *FIELDS, "eligible", "route", "strict_limit", "initial", "strict")


def infer(signal, fs, person):
    db, sep, key = person.partition("-")
    if db != "icentia" or not sep or not key or key != key.strip().lower():
        raise ValueError("Expected an Icentia patient identifier")
    grids, d = native(signal, fs, key)
    p, calls = grids["previous"]
    grid = grids["adaptive"]
    row = native_features(signal, fs, p, calls, grid[1], d)
    grid, row = current(grid, row)
    row.update(context(signal, fs, p, calls, row["peaks"]))
    grid = prior(grid, row, read("bcm-frozen"))[0]["adaptive"]
    peaks = p[grid[1] == 1]
    grid = transfer(grid, peaks, *direct(signal, fs, p, peaks), read("cpt-frozen"))[0]["strict"]
    peaks = p[grid[1] == 1]
    return policy(grid, peaks, *extract(signal, fs, p, calls, peaks), read("nqr-frozen"))


def review(signal, fs, person):
    grids, d = infer(signal, fs, person)
    previous = grids["previous"][1]
    by_index = {j: i for i, j in enumerate(np.flatnonzero(previous == 1))}
    for j, (peak, label) in enumerate(zip(*grids["strict"], strict=True)):
        i = by_index.get(j)
        if i is None:
            detail = [""] * (len(FIELDS) + 3)
        else:
            route = d["route"][i]
            eligible = d["eligible"][i]
            detail = [
                *[d[k][i] if eligible or k not in ("score", "limit") else "" for k in FIELDS],
                eligible,
                ROUTES[route] if eligible else "",
                d["limit"][i] + 0.025 if eligible else "",
            ]
        yield peak, LABELS[previous[j]], *detail, LABELS[grids["adaptive"][1][j]], LABELS[label]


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
