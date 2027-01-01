"""Audit one physical ECG lead offline using frozen ventricular suppression limits."""

from functools import lru_cache
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scripts.lqr_review import infer as baseline, LABELS
from scripts.pnm_calibrate import FROZEN, MODEL, inputs, sources
from src.pnm_features import describe
from src.pnm import scores, decide, apply, ROUTES


@lru_cache(None)
def bundle():
    model = json.loads(MODEL.read_text())
    cfg = json.loads(FROZEN.read_text())
    if model["sources"] != sources() or cfg["sources"] != inputs():
        raise ValueError("Incompatible verifier")
    return model, cfg["config"]


def restrict(info):
    """Reserve automatic N calls for the recurring wide morphology route."""
    allowed = info["route"] == ROUTES.index("repetitive")
    return dict(info, initial=info["restore"], restore=info["restore"] & allowed)


def verify(grid, pos, x):
    model, cfg = bundle()
    z = scores(x, model)
    info = restrict(decide(x, z, cfg))
    return apply(grid, pos, info), dict(info, z=z)


def infer(signal, fs, patient):
    (a, b), grid, _, _, _ = baseline(signal, fs, patient)
    pos, x = describe(signal, fs, grid, a[b == 2])
    out, info = verify(grid, pos, x)
    return grid, out, pos, info


def review(signal, fs, patient):
    (p, q), (_, calls), pos, info = infer(signal, fs, patient)
    by_peak = {peak: i for i, peak in enumerate(pos)}
    for t, b, c in zip(p, q, calls, strict=True):
        i = by_peak.get(t)
        values = [""] * 7
        if i is not None:
            route = info["route"][i]
            values = [
                int(info["protected"][i]),
                ROUTES[route] if route >= 0 else "",
                *info["z"][i],
                info["reject_margin"][i] if route >= 0 else "",
                info["normal_margin"][i] if route >= 0 else "",
            ]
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
            "peak_360hz previous protected route v_logit n_logit artifact_logit reject_margin normal_margin verified".split()
        )
        writer.writerows(rows)
