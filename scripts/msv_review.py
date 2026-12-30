"""Audit multiscale S/V decisions on a single physical lead, with no labels at inference."""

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
from src.msv_policy import evaluate
from src.msv_consensus import consensus
from src.rsn import normalize


def review(signal, fs, person, *, preserve_s=False, initial=False):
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
    grids, d = (evaluate if initial else consensus)(a)
    old = dict(zip(*grids["previous"], strict=True))
    after = dict(zip(*grids["preserve_s" if preserve_s else "adaptive"], strict=True))
    fields = ("band0", "band1", "band2", "jitter", "pre", "post", "corr", "support", "neighbors")
    audit = {
        q: (
            *(a[f][i] for f in fields),
            d["votes"][i],
            d["disagreement"][i] if a["mv"][i] > 0 else "",
            int(d["dense"]),
        )
        for i, q in enumerate(a["q"])
    }
    for q in sorted(after.keys() | audit.keys()):
        yield (
            q,
            LABELS[old[q]] if q in old else "",
            *audit.get(q, ("",) * 12),
            LABELS[after[q]] if q in after else "EXCLUDED",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--lead", required=True)
    parser.add_argument("--patient", required=True)
    parser.add_argument("--fs", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--initial", action="store_true", help="Replay the original multiscale policy")
    parser.add_argument("--preserve-s", action="store_true", help="Keep all earlier S decisions")
    args = parser.parse_args()
    with args.input.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if (reader.fieldnames or []).count(args.lead) != 1:
            parser.error("Expected one unambiguous lead name")
        signal = np.array([float(row[args.lead]) for row in reader])
    rows = list(review(signal, args.fs, args.patient, preserve_s=args.preserve_s, initial=args.initial))
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "peak_360hz",
                "previous",
                "contrast_3_16",
                "contrast_7_32",
                "contrast_15_42",
                "jitter_s",
                "pre_s",
                "post_s",
                "normal_similarity",
                "support",
                "alternating_neighbors",
                "s_votes",
                "v_disagreement",
                "dense",
                "adaptive",
            ]
        )
        writer.writerows(rows)
