"""Audit one physical lead with the frozen patient-balanced recovery rule."""

import argparse
import csv
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
from scripts.avd_review import LABELS, baseline, candidates, verify, models
from scripts.lqr_calibrate import BANK, FROZEN, inputs, sources
from src.lqr_features import extract
from src.lqr import retrieve, NAMES
from src.lqr_policy import recover, ROUTES


@lru_cache(None)
def bundle():
    cfg = json.loads(FROZEN.read_text())
    bank = json.loads(BANK.read_text())
    if cfg["sources"] != inputs() or bank["sources"] != sources() or bank["fields"] != NAMES:
        raise ValueError("Incompatible retrieval model")
    for group in bank["bank"].values():
        group["vectors"] = np.asarray(group["vectors"], np.float32)
    return cfg["modes"], bank["bank"]


def features(peaks, x, desc, person):
    _, bank = bundle()
    keep = x[:, 0] != 2
    return peaks[keep], np.column_stack([x[keep], retrieve(desc[keep], person, bank)])


def infer(signal, fs, person):
    p, _, q, _, _ = baseline(signal, fs, person)
    peaks, types, x = candidates(signal, fs, p, q)
    before, info = verify((p, q), peaks, types, x, models())
    pos, f = features(*extract(signal, fs, before, peaks, x, info), person)
    modes, _ = bundle()
    out, details = recover(before, pos, f, modes)
    return before, out, pos, f, details


def review(signal, fs, person):
    (p, q), (after, calls), pos, _, info = infer(signal, fs, person)
    prev = dict(zip(p, q, strict=True))
    evidence = {
        pos[i]: (ROUTES[info["route"][i]], info["base"][i], info["cross"][i], info["margin"][i])
        for i in np.flatnonzero(info["route"] >= 0)
    }
    for t, c in zip(after, calls, strict=True):
        yield int(t), LABELS[prev.get(t, 5)], *evidence.get(t, ("",) * 4), LABELS[c]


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
        writer.writerow(["peak_360hz", "previous", "route", "local", "transfer", "margin", "verified"])
        writer.writerows(rows)
