"""Blind single-lead audit of unresolved additions on the RSN selective timeline."""

import argparse
import csv
from pathlib import Path
import numpy as np
from scripts.arr_cache import split
from scripts.dro_report import read
from scripts.pv_review import LABELS
from scripts.rsn_baseline import settings, classify as previous
from scripts.rsn_candidates import candidates
from src.arr import features, FIELDS
from src.arr_policy import classify
from src.arr_consistency import stable
from src.rsn import normalize


def review(signal, fs, person, policy="stable"):
    if policy not in ("stable", "full", "strict", "s_only"):
        raise ValueError("Invalid policy")
    db, sep, key = person.partition("-")
    if not db or not sep or not key or person != person.strip().lower():
        raise ValueError("Expected a group identifier such as icentia-p00472")
    roles = settings()["protocol"]
    if person == "mghdb-mgh229" or person in roles["fit"] + roles["calibration"] + roles["risk"]:
        raise ValueError("Patient used by previous classifier")
    cfg = read("arr-frozen")
    groups = split()
    if cfg["roles"] != groups:
        raise ValueError("Changed development split")
    if db == "icentia" and key in groups["train"] + groups["calibration"]:
        raise ValueError("Patient used in recovered beat model")
    normalize(signal, fs)
    p, pred = previous(signal, fs, person)
    a = dict(p=p, pred=pred, **candidates(signal, fs, person, p))
    peaks, labels, idx, x = features(signal, fs, a)
    out, s, n = (stable if policy == "stable" else classify)(labels, idx, x, cfg)
    columns = [
        FIELDS.index(name) for name in ("pre", "post", "rr", "local_similarity", "template_support")
    ]
    scores = {i: (*x[j, columns], s[j], n[j]) for j, i in enumerate(idx)}
    for i, peak in enumerate(peaks):
        yield peak, LABELS[labels[i]], *scores.get(i, ("",) * 7), LABELS[out[policy][i]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--lead", required=True)
    parser.add_argument("--patient", required=True)
    parser.add_argument("--fs", type=float, required=True)
    parser.add_argument("--policy", choices=["stable", "full", "strict", "s_only"], default="stable")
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
                "pre_ratio",
                "post_ratio",
                "rr_seconds",
                "local_similarity",
                "anchors",
                "s_score",
                "n_score",
                "decision",
            ]
        )
        writer.writerows(rows)


if __name__ == "__main__":
    main()
