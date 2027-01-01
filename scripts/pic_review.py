"""Audit one physical Icentia lead offline without annotation inputs."""

import argparse
import csv
from pathlib import Path
import numpy as np
from scripts.cmr_review import inputs, read, LABELS, extend
from src.pic import GROUPS, policy

HEADER = (
    "peak_360hz",
    "previous",
    "group",
    "local",
    "metric",
    "advantage",
    "dispersion",
    "margin",
    "strict",
    "adaptive",
)


def review(signal, fs, person):
    args = inputs(signal, fs, person)
    (p, before), _ = extend(*args, read("cmr-extension"))
    keep = before[args[0][1] == 1] == 1
    ids = np.flatnonzero(before == 1)
    patients = np.repeat(person.partition("-")[2], len(ids))
    (_, after), details = policy(
        (p, before), p[ids], args[2][keep], args[3][keep], patients, read("pic-frozen")
    )
    evidence = {}
    strict = before.copy()
    strict[ids[details["strict"]]] = 2
    for i in np.flatnonzero(details["eligible"]):
        evidence[ids[i]] = (
            GROUPS[details["group"][i]],
            *[details[n][i] for n in ("local", "metric", "advantage", "dispersion", "margin")],
        )
    for j, peak in enumerate(p):
        yield (
            int(peak),
            LABELS[before[j]],
            *evidence.get(j, ("",) * 6),
            LABELS[strict[j]],
            LABELS[after[j]],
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
