"""Audit beat context verification from one physical ECG lead without references."""

import argparse
import csv
from pathlib import Path
import numpy as np
from scripts.dro_report import read
from scripts.ibv_review import extract_features, last, residual, first, morphology, cross, LABELS
from scripts.ibv_transfer import native
from scripts.apv_cache import residual as remaining, native_features
from src.apv_features import extract
from scripts.bcm_cache import residual as current
from src.bcm_features import extract as context
from src.bcm import policy, FIELDS, ROUTES

HEADER = ("peak_360hz", "previous", *FIELDS, "eligible", "route", "adaptive")


def infer(signal, fs, person, mode="sparse"):
    if mode == "native":
        db, sep, key = person.partition("-")
        if db != "icentia" or not sep or not key or key != key.strip().lower():
            raise ValueError("Expected an Icentia patient identifier")
        grids, d = native(signal, fs, key)
        p, original = grids["previous"]
        grid = grids["adaptive"]
        q, calls = p, original
        row = native_features(signal, fs, p, original, grid[1], d)
    elif mode == "sparse":
        grid, data, a, k = extract_features(signal, fs, person)
        q = a["q"]
        calls = a["call"] if len(q) else np.empty(0, int)
        grid, _ = last(*residual(*first(grid, data)))
        d = morphology(signal, fs, a, grid[0][grid[1] == 1])
        d.update(cross(d, k, read("ibv-bank")))
        grid, d = remaining(grid, d)
        peaks = grid[0][grid[1] == 1]
        row = dict(d, peaks=peaks, **extract(signal, fs, a, peaks))
    else:
        raise ValueError("Unknown input timeline")
    grid, row = current(grid, row)
    row.update(
        context(signal, fs, q, calls, row["peaks"]), native=np.full(len(row["peaks"]), mode == "native")
    )
    return policy(grid, row, read("bcm-frozen"))


def review(signal, fs, person, mode="sparse"):
    grids, d = infer(signal, fs, person, mode)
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
                *[d[k][i] if eligible or k not in ("score", "limit") else "" for k in FIELDS],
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
    parser.add_argument("--mode", choices=("sparse", "native"), default="sparse")
    args = parser.parse_args()
    with args.input.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if (reader.fieldnames or []).count(args.lead) != 1:
            parser.error("Expected one unambiguous lead name")
        signal = np.array([float(row[args.lead]) for row in reader])
    rows = list(review(signal, args.fs, args.patient, args.mode))
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(HEADER)
        writer.writerows(rows)
