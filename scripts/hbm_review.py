"""Audit one physical lead offline with frozen prototypes and no annotation inputs."""

import argparse
import csv
from pathlib import Path
import numpy as np
from scripts.cmr_review import inputs, extend, LABELS, read
from src.pic import policy as prior
from src.hbm import GROUPS, policy
from src.hbm_features import match

HEADER = ("peak_360hz", "previous", "group", "score", "risk", "margin", "adaptive")


def infer(signal, fs, person):
    args = inputs(signal, fs, person)
    (p, cmr), _ = extend(*args, read("cmr-extension"))
    filter_cmr = cmr[args[0][1] == 1] == 1
    x, ok = args[2][filter_cmr], args[3][filter_cmr]
    ids = np.flatnonzero(cmr == 1)
    patients = np.repeat(person.partition("-")[2], len(ids))
    (_, before), info = prior((p, cmr), p[ids], x, ok, patients, read("pic-frozen"))
    keep = ~info["active"]
    local, valid = match(signal, fs, p, before)
    (_, after), details = policy(
        (p, before), p[before == 1], x[keep], ok[keep] & valid, local, read("hbm-frozen")["multi"]
    )
    return p, before, after, details


def review(signal, fs, person):
    p, before, after, info = infer(signal, fs, person)
    ids = np.flatnonzero(before == 1)
    evidence = {
        ids[i]: (GROUPS[info["group"][i]], info["score"][i], info["risk"][i], info["margin"][i])
        for i in np.flatnonzero(info["eligible"])
    }
    for j, peak in enumerate(p):
        yield int(peak), LABELS[before[j]], *evidence.get(j, ("",) * 4), LABELS[after[j]]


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
