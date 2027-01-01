"""Review a physical Icentia lead offline without reference annotations."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scripts.nqr_review import infer, LABELS, read
from src.nqr_guard import guarded
from src.nqr_features import FIELDS
from src.amv import policy, ROUTES, VIEWS
from scripts.amv_confirmation import FILE

HEADER = ("peak_360hz", "previous", "route", *VIEWS, "uncertainty", "margin", "initial", "adaptive")


def review(signal, fs, person):
    grids, d = infer(signal, fs, person)
    p, pred = guarded(grids, d)
    keep = pred[grids["previous"][1] == 1] == 1
    x = np.column_stack([d[n][keep] for n in FIELDS])
    idx = np.flatnonzero(pred == 1)
    inputs = ((p, pred), p[idx], x, d["ok"][keep])
    (_, initial), _ = policy(*inputs, read("amv-frozen"))
    (_, out), info = policy(*inputs, json.loads(FILE.read_text()))
    details = {}
    for i in np.flatnonzero(info["candidate"].any(axis=1)):
        j = info["route"][i]
        details[idx[i]] = (ROUTES[j], *info["views"][i, j], info["uncertainty"][i], info["margin"][i, j])
    for j, peak in enumerate(p):
        yield (
            int(peak),
            LABELS[pred[j]],
            *details.get(j, ("",) * (len(VIEWS) + 3)),
            LABELS[initial[j]],
            LABELS[out[j]],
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
