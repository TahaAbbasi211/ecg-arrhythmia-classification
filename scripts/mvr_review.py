"""Export protected classifications and audited new single-lead events offline."""

import argparse
import csv
from pathlib import Path
import numpy as np
from scripts.arr_cache import split
from scripts.dro_report import read
from scripts.mvr_data import raw_grid
from scripts.pv_review import LABELS
from scripts.rsn_baseline import settings
from src.mvr import prepare, FIELDS
from src.mvr_policy import evaluate
from src.mvr_consistency import evaluate as refined
from src.rsn import normalize


def review(signal, fs, person, policy="refined"):
    db, sep, key = person.partition("-")
    if (
        not db
        or not sep
        or not key
        or person != person.strip().lower()
        or policy not in ("balanced", "morphology", "refined")
    ):
        raise ValueError("Invalid patient ID or policy")
    roles = settings()["protocol"]
    if person == "mghdb-mgh229" or person in roles["fit"] + roles["calibration"] + roles["risk"]:
        raise ValueError("Previous model participant")
    cfg = read("mvr-frozen")
    subjects = split()
    if subjects != cfg["roles"] or (
        db == "icentia" and key in subjects["train"] + subjects["calibration"]
    ):
        raise ValueError("Invalid development split or participant")
    normalize(signal, fs)
    a = prepare(signal, fs, raw_grid(signal, fs, person), read("arr-frozen"))
    grids, prob = (refined if policy == "refined" else evaluate)(a, cfg)
    old = dict(zip(a["p"], a["base"], strict=True))
    after = dict(zip(*grids[policy], strict=True))
    cols = [
        FIELDS.index(c)
        for c in (
            "pre",
            "post",
            "relative_width",
            "relative_slope",
            "local_shape",
            "ventricular_support",
        )
    ]
    evidence = {q: (*a["x"][j, cols], prob["S"][j], prob["V"][j]) for j, q in enumerate(a["q"])}
    for q in sorted(after.keys() | evidence.keys()):
        yield (
            q,
            LABELS[old[q]] if q in old else "",
            *evidence.get(q, ("",) * 8),
            LABELS[after[q]] if q in after else "EXCLUDED",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--lead", required=True)
    parser.add_argument("--patient", required=True)
    parser.add_argument("--fs", type=float, required=True)
    parser.add_argument("--policy", choices=["balanced", "morphology", "refined"], default="refined")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.input.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if (reader.fieldnames or []).count(args.lead) != 1:
            parser.error("Expected one unambiguous lead name")
        signal = np.array([float(row[args.lead]) for row in reader])
    rows = list(review(signal, args.fs, args.patient, args.policy))
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "peak_360hz",
                "previous",
                "pre",
                "post",
                "relative_width",
                "relative_slope",
                "local_shape",
                "ventricular_support",
                "s_score",
                "v_score",
                "decision",
            ]
        )
        writer.writerows(rows)
