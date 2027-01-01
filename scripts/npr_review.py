"""Audit normal and supraventricular reclassification on a single physical lead."""

from functools import lru_cache
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scripts.pnm_review import infer as baseline, LABELS
from scripts.npr_calibrate import FROZEN, MODEL, inputs, validate
from scripts.npr_train import read_bank
from src.npr_features import extract
from src.npr import features, predict
from src.npr_policy import ROUTES, decide, apply


@lru_cache(None)
def bundle():
    model = json.loads(MODEL.read_text())
    validate(model)
    cfg = json.loads(FROZEN.read_text())
    if cfg["sources"] != inputs():
        raise ValueError("Incompatible decision policy")
    return read_bank(), model["models"], cfg["limits"]


def verify(grid, peaks, x, d, patient):
    bank, models, limits = bundle()
    full = features(x, d[: len(x)], patient, bank)
    info = decide(full, predict(full, models), limits)
    return apply(grid, peaks, info), info


def infer(signal, fs, patient):
    (_, prior), grid, checked, _ = baseline(signal, fs, patient)
    pos, x, d, _ = extract(signal, fs, grid, checked, prior)
    out, info = verify(grid, pos, x, d, patient)
    return grid, out, pos, info


def review(signal, fs, patient):
    (p, q), (_, calls), pos, info = infer(signal, fs, patient)
    by_peak = {peak: i for i, peak in enumerate(pos)}
    for t, b, c in zip(p, q, calls, strict=True):
        i = by_peak.get(t)
        values = [""] * (len(ROUTES) + 2)
        if i is not None:
            values = [info["transfer"][i], info["atrial"][i], *info["margin"][i]]
        yield int(t), LABELS[b], *values, LABELS[c]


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
        writer.writerow(
            [
                "peak_360hz",
                "previous",
                "transfer",
                "atrial",
                *[n + "_margin" for n in ROUTES],
                "verified",
            ]
        )
        writer.writerows(rows)
