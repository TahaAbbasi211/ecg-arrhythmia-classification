"""Audit one physical lead offline. Future beats are required."""

from pathlib import Path
import csv
import argparse
import numpy as np
from scripts.hbm_review import infer as baseline, read, LABELS
from src.spv_features import extract, FIELDS
from src.spv import ROUTES, policy

HEADER = ("peak_360hz", "previous", "route", "offset_ms", "coupling", "following", "margin", "adaptive")


def infer(signal, fs, person):
    p, _, pred, _ = baseline(signal, fs, person)
    views = extract(signal, fs, p, pred, variants=True)
    (_, out), details = policy((p, pred), p[pred == 1], views, read("spv-frozen"))
    return p, pred, out, details, views


def review(signal, fs, person):
    p, before, after, info, views = infer(signal, fs, person)
    ids = np.flatnonzero(before == 1)
    f = dict(zip(FIELDS, views["adaptive"][0].T, strict=True))
    evidence = {
        ids[i]: (
            ROUTES[info["route"][i]],
            f["offset"][i],
            f["coupling"][i],
            f["pause"][i],
            info["margin"][i],
        )
        for i in np.flatnonzero(info["eligible"])
    }
    for j, peak in enumerate(p):
        yield int(peak), LABELS[before[j]], *evidence.get(j, ("",) * 5), LABELS[after[j]]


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
