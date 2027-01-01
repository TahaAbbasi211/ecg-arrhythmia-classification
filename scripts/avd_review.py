"""Audit one physical lead offline. Existing V calls can be rejected without deleting peaks."""

import argparse
import csv
from pathlib import Path
import numpy as np
from scripts.cld_review import infer as baseline, LABELS, read
from src.avd import FIELDS, predict
from src.avd_guard import ROUTES, decisions, apply
from src.avd_features import candidates


def models():
    trees = read("avd-trees")
    cfg = read("avd-frozen")
    if trees["fields"] != FIELDS or tuple(cfg["routes"]) != ROUTES:
        raise ValueError("Incompatible verifier")
    return trees["models"], cfg["limits"]


def preserve(x):
    """Keep broad premature beats with a compensating interval and a ventricular match."""
    f = dict(zip(FIELDS, x.T, strict=True))
    return (
        (f["type"] == 2)
        & (f["width"] >= 80)
        & (f["pre_rel"] < 0.9)
        & (f["post_rel"] > 1.1)
        & (abs(f["cycle"] - 2) <= 0.25)
        & (f["v_fit"] > 0.75)
        & (f["advantage"] > 0.25)
    )


def verify(grid, peaks, types, x, bundle, score=None, protect=True):
    if len(peaks) != len(x) or not np.array_equal(types, x[:, -1]):
        raise ValueError("Misaligned features")
    trees, limits = bundle
    if score is None:
        score = predict(x, trees)
    info = decisions(x, score, limits)
    info["protected"] = info["active"] & preserve(x) & protect
    info["active"] &= ~info["protected"]
    return apply(grid, peaks, types, info["active"]), dict(info, score=score)


def infer(signal, fs, person):
    p, _, q, _, _ = baseline(signal, fs, person)
    peaks, types, x = candidates(signal, fs, p, q)
    after, info = verify((p, q), peaks, types, x, models())
    return (p, q), after, peaks, types, info


def review(signal, fs, person):
    (p, q), (out, calls), peaks, _, info = infer(signal, fs, person)
    prior = dict(zip(p, q, strict=True))
    evidence = {
        peak: (ROUTES[info["route"][i]], info["score"][i], info["margin"][i], int(info["protected"][i]))
        for i, peak in enumerate(peaks)
        if info["route"][i] >= 0
    }
    for peak, label in zip(out, calls, strict=True):
        yield int(peak), LABELS[prior.get(peak, 5)], *evidence.get(peak, ("",) * 4), LABELS[label]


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
        writer.writerow(["peak_360hz", "previous", "route", "logit", "margin", "protected", "verified"])
        writer.writerows(rows)
