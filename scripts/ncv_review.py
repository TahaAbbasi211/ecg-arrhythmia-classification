"""Audit one physical lead offline. Future beats are required."""

from pathlib import Path
import csv
import argparse
import numpy as np
from scripts.spv_review import infer as baseline, read, LABELS
from src.ncv_features import track, FIELDS
from src.ncv import ROUTES, policy

HEADER = ("peak_360hz", "previous", "route", "coupling", "following", "rr_scale", "margin", "adaptive")


def infer(signal, fs, person):
    p, _, pred, prior, views = baseline(signal, fs, person)
    keep = ~prior["active"]
    x, ok = views["adaptive"]
    features, valid = track(signal, fs, p, pred, x[keep], ok[keep])
    (_, out), details = policy((p, pred), p[pred == 1], features, valid, read("ncv-frozen"))
    return p, pred, out, details, features, valid


def review(signal, fs, person):
    p, before, after, info, x, _ = infer(signal, fs, person)
    ids = np.flatnonzero(before == 1)
    f = dict(zip(FIELDS, x.T, strict=True))
    evidence = {
        ids[i]: (
            ROUTES[info["route"][i]],
            f["early"][i],
            f["following"][i],
            f["rr_scale"][i],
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
