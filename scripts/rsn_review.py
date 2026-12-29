"""Export a research-only single-lead audit with previous, recovered and excluded calls."""

import argparse
import csv
from pathlib import Path
import numpy as np
from scripts.pv_review import LABELS
from scripts.rsn_baseline import settings, classify
from scripts.rsn_candidates import candidates
from src.rsn import timelines, normalize


def review(signal, fs, person, policy="targeted"):
    if policy not in ("targeted", "selective", "verified"):
        raise ValueError("Invalid rescue policy")
    group, separator, key = person.partition("-")
    if not group or not separator or not key or person != person.strip().lower():
        raise ValueError("Expected a group identifier such as icentia-p00018")
    split = settings()["protocol"]
    if person == "mghdb-mgh229" or person in split["fit"] + split["calibration"] + split["risk"]:
        raise ValueError("Patient used to fit this model")
    normalize(signal, fs)
    p, pred = classify(signal, fs, person)
    a = candidates(signal, fs, person, p)
    final, calls = timelines(dict(p=p, pred=pred, **a))[policy]
    before = dict(zip(p, pred, strict=True))
    after = dict(zip(final, calls, strict=True))
    evidence = {peak: i for i, peak in enumerate(a.get("q", ()))}
    for peak in sorted(before.keys() | after.keys() | evidence.keys()):
        old = LABELS[before[peak]] if peak in before else ""
        new = LABELS[after[peak]] if peak in after else "EXCLUDED"
        i = evidence.get(peak)
        yield (
            peak,
            old,
            new,
            *(
                a[k][i] if i is not None else ""
                for k in ("safe", "contrast", "concentration", "amplitude", "votes")
            ),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--lead", required=True)
    parser.add_argument("--fs", type=float, required=True)
    parser.add_argument("--patient", required=True)
    parser.add_argument("--policy", choices=["targeted", "selective", "verified"], default="targeted")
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
                "decision",
                "outside_artifact",
                "contrast",
                "concentration",
                "amplitude",
                "votes",
            ]
        )
        writer.writerows(rows)


if __name__ == "__main__":
    main()
