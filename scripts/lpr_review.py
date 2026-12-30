"""Audit local template and rhythm decisions on a single physical lead, with no labels at inference."""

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
from src.lpr import extract as local
from src.lpr_policy import policy as first
from src.lpr_isolated import policy
from src.rsn import normalize

FIELDS = (
    "recent",
    "future",
    "repeats",
    "triplet",
    "ratio",
    "agreement",
    "stability",
    "minimum",
    "maximum",
    "gain",
    "support",
    "corr",
    "l",
    "r",
    "ms",
    "mv",
    "pv",
)
HEADER = ("peak_360hz", "previous", *FIELDS, "action", "adaptive")


def review(signal, fs, person, *, initial=False):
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
    features = local(signal, fs, extract(signal, fs, a), a)
    grids, d = (first if initial else policy)(features)
    for i, (peak, label) in enumerate(zip(*grids["adaptive"], strict=True)):
        action = "abstain" if d["suppress"][i] else "recover" if d["recover"][i] else "keep"
        yield (
            peak,
            LABELS[features["baseline"][i]],
            *(features[k][i] for k in FIELDS),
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
    parser.add_argument("--initial", action="store_true", help="Use the first local template policy")
    args = parser.parse_args()
    with args.input.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if (reader.fieldnames or []).count(args.lead) != 1:
            parser.error("Expected one unambiguous lead name")
        signal = np.array([float(row[args.lead]) for row in reader])
    rows = list(review(signal, args.fs, args.patient, initial=args.initial))
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(HEADER)
        writer.writerows(rows)
