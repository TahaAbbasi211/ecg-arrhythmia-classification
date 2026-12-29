"""Audit new S/V decisions on a single physical lead, with no labels at inference."""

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
from src.pim_policy import evaluate
from src.pim_timing import guarded
from src.rsn import normalize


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
    a = prepare(signal, fs, raw_grid(signal, fs, person), read("arr-frozen"))
    grids, prob = (evaluate if initial else guarded)(a, cfg)
    old = dict(zip(*grids["refined"], strict=True))
    after = dict(zip(*grids["adaptive"], strict=True))
    evidence = {q: (prob["S"][i], prob["V"][i]) for i, q in enumerate(a["q"])}
    for q in sorted(after.keys() | evidence.keys()):
        yield (
            q,
            LABELS[old[q]] if q in old else "",
            *evidence.get(q, ("", "")),
            LABELS[after[q]] if q in after else "EXCLUDED",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--lead", required=True)
    parser.add_argument("--patient", required=True)
    parser.add_argument("--fs", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--initial", action="store_true", help="Replay the first prototype policy")
    args = parser.parse_args()
    with args.input.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if (reader.fieldnames or []).count(args.lead) != 1:
            parser.error("Expected one unambiguous lead name")
        signal = np.array([float(row[args.lead]) for row in reader])
    rows = list(review(signal, args.fs, args.patient, initial=args.initial))
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["peak_360hz", "refined", "s_score", "v_score", "adaptive"])
        writer.writerows(rows)
