"""Run the selective expert S/V audit on a two-lead recording."""

import argparse
import csv
from pathlib import Path
import numpy as np
from scripts.dro_report import read
from scripts.pv_review import LABELS
from scripts.tcr_tail import grid
from scripts.sme_train import protocol
from scripts.hba_cache import residual as earlier
from scripts.sme_cache import residual
from src.sme_policy import evaluate, ROUTES


def decide_record(a, person, cfg):
    policies, s = evaluate(a, person, cfg)
    rows = {
        i: (
            s["previous"][j],
            s["morphology"][j],
            s["rhythm"][j],
            s["fusion"][j],
            s["pooled"][j],
            s["mixture"][j],
            s["spread"][j],
            s["priority"][j],
            cfg["risk"]["limit"],
            "S" if s["route"][j] == 3 else "",
            ROUTES[s["route"][j]],
        )
        for j, i in enumerate(a["idx"])
    }
    for j, peak in enumerate(a["p"]):
        before = LABELS[a["prior"][j]] if a["keep"][j] else "EXCLUDED"
        final = LABELS[policies["full"][j]] if a["keep"][j] else "EXCLUDED"
        yield peak, before, *rows.get(j, ("",) * 11), final


def audit(signal, fs, person):
    cfg = read("sme-frozen")
    split = cfg["protocol"]
    group, separator, key = person.partition("-")
    if not group or not separator or not key or person != person.strip().lower():
        raise ValueError("Expected a group identifier such as svdb-852")
    if split != protocol():
        raise ValueError("Changed inputs")
    if person == "mghdb-mgh229" or person in split["fit"] + split["calibration"] + split["risk"]:
        raise ValueError("Patient used to fit this model")
    row = grid(signal, fs, person)
    previous = earlier(row, person)
    previous["keep"] = row["keep"]
    a = residual(previous, person)
    a.update(p=row["p"], keep=row["keep"])
    yield from decide_record(a, person, cfg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--leads", nargs=2, required=True)
    parser.add_argument(
        "--patient", required=True, help="Canonical database and group ID, for example svdb-852"
    )
    parser.add_argument("--fs", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.input.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if len(set(args.leads)) != 2 or any((reader.fieldnames or []).count(k) != 1 for k in args.leads):
            parser.error("Provide two distinct ECG columns")
        signal = np.asarray([[float(r[k]) for k in args.leads] for r in reader], float)
    if not signal.size or not np.isfinite(signal).all() or not np.isfinite(args.fs) or args.fs <= 0:
        parser.error("Expected finite signals and positive sampling rate")
    rows = list(audit(signal, args.fs, args.patient))
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "peak_360hz",
                "previous",
                "previous_p_s",
                "morphology_p_s",
                "rhythm_p_s",
                "fusion_p_s",
                "pooled_p_s",
                "mixture_p_s",
                "expert_sd",
                "priority",
                "initial_limit",
                "review_proposal",
                "route",
                "research_decision",
            ]
        )
        writer.writerows(rows)
    print(len(rows), "detections,", sum(row[1] != row[-1] for row in rows), "changes. Research only.")


if __name__ == "__main__":
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(1)
    with threadpool_limits(1):
        main()
