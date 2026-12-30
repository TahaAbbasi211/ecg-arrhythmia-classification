"""Audit pre-QRS and rhythm decisions on a single physical lead, with no labels at inference."""

import argparse
import csv
from pathlib import Path
import numpy as np
from scripts.dro_report import read
from scripts.mvr_data import raw_grid
from scripts.pim_model import settings
from scripts.pv_review import LABELS
from scripts.rsn_baseline import settings as baseline
from src.mvr import prepare
from src.msv import evidence
from src.psr import extract
from src.psr_policy import policy
from src.rsn import normalize

FIELDS = ("left", "right", "noise", "l", "r", "mad", "corr", "ms", "mv", "pv", "valid", "pcorr", "amp")
HEADER = (
    "peak_360hz",
    "previous",
    "pre_ratio",
    "post_ratio",
    "scatter_local",
    "repaired_pre_ratio",
    "repaired_post_ratio",
    "repaired_scatter",
    "qrs_corr",
    "model_s",
    "model_v",
    "encoder_v",
    "p_valid",
    "p_corr",
    "p_relative_norm",
    "anchors",
    "coherence",
    "scatter",
    "s_scatter",
    "action",
    "adaptive",
)


def review(signal, fs, person):
    db, sep, key = person.partition("-")
    if not sep or not db or not key or person != person.strip().lower():
        raise ValueError("Invalid patient ID")
    cfg = settings()
    roles = cfg["model"]["roles"]
    training = baseline()["protocol"]
    if (
        person == "mghdb-mgh229"
        or person in training["fit"] + training["calibration"] + training["risk"]
        or (db == "icentia" and key in roles["train"] + roles["calibration"])
    ):
        raise ValueError("Development participant")
    normalize(signal, fs)
    raw = raw_grid(signal, fs, person)
    base = prepare(signal, fs, raw, read("arr-frozen"))
    a = evidence(signal, fs, raw, base, cfg)
    features = extract(signal, fs, a)
    grids, d = policy(features)
    for i, (peak, label) in enumerate(zip(*grids["adaptive"], strict=True)):
        action = "abstain" if d["suppress"][i] else "recover" if d["recover"][i] else "keep"
        yield (
            peak,
            LABELS[features["pred"][i]],
            *(features[k][i] for k in FIELDS),
            features["anchors"],
            features["coherence"],
            features["scatter"],
            d["local"],
            action,
            LABELS[label],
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
