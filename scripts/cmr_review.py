"""Print offline ventricular evidence on one physical Icentia lead without annotations."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scripts.amv_review import infer, guarded, read, FILE, policy, LABELS
from src.cmr_features import BASE, retrieve
from src.cmr import policy as classify, ROUTES
from src.cmr_extension import extend, EXTRA
from src.cmr_strict import BUFFER

HEADER = ("peak_360hz", "previous", "route", "score", "uncertainty", "margin", "confidence", "adaptive")
COMPARISON = (
    "peak_360hz",
    "previous",
    "primary",
    "strict",
    "additional_route",
    "margin",
    "confidence",
    "extended",
)


def inputs(signal, fs, person):
    grids, d = infer(signal, fs, person)
    p, pred = guarded(grids, d)
    keep = pred[grids["previous"][1] == 1] == 1
    x = np.column_stack([d[n][keep] for n in BASE])
    ok = d["ok"][keep]
    (p, before), prior = policy((p, pred), p[pred == 1], x, ok, json.loads(FILE.read_text()))
    retained = ~prior["active"]
    features, valid = retrieve(signal, fs, p, before)
    idx = np.flatnonzero(before == 1)
    return (
        (p, before),
        p[idx],
        np.column_stack([x[retained], features]),
        ok[retained] & valid,
        read("cmr-frozen"),
    )


def review(signal, fs, person):
    args = inputs(signal, fs, person)
    p, before = args[0]
    idx = np.flatnonzero(before == 1)
    (_, out), details = classify(*args)
    evidence = {}
    for i in np.flatnonzero(details["eligible"]):
        evidence[idx[i]] = (
            ROUTES[details["route"][i]],
            *[details[n][i] for n in ("score", "uncertainty", "margin", "confidence")],
        )
    for j, peak in enumerate(p):
        yield (int(peak), LABELS[before[j]], *evidence.get(j, ("",) * 5), LABELS[out[j]])


def compare(signal, fs, person):
    args = inputs(signal, fs, person)
    p, before = args[0]
    (_, primary), initial = classify(*args)
    (_, out), details = extend(*args, read("cmr-extension"))
    idx = dict(zip(np.flatnonzero(before == 1), range(len(args[1])), strict=True))
    for j, peak in enumerate(p):
        i = idx.get(j)
        buffered = primary[j]
        extra = ("", "", "")
        if i is not None:
            if initial["margin"][i] <= BUFFER:
                buffered = before[j]
            if initial["eligible"][i] and not initial["active"][i]:
                extra = (EXTRA[details["route"][i]], details["margin"][i], details["confidence"][i])
        yield (
            int(peak),
            LABELS[before[j]],
            LABELS[primary[j]],
            LABELS[buffered],
            *extra,
            LABELS[out[j]],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--lead", required=True)
    parser.add_argument("--patient", required=True)
    parser.add_argument("--fs", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    with args.input.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if (reader.fieldnames or []).count(args.lead) != 1:
            parser.error("Expected one unambiguous lead name")
        signal = np.array([float(row[args.lead]) for row in reader])
    rows = list((compare if args.compare else review)(signal, args.fs, args.patient))
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(COMPARISON if args.compare else HEADER)
        writer.writerows(rows)
