"""Run the aligned prototype research S/V audit on one or two leads."""

import argparse
import csv
from pathlib import Path
import numpy as np
from scripts.dro_report import read
from scripts.pv_review import LABELS
from scripts.tcr_tail import grid
from scripts.cpa_train import protocol
from scripts.rbf_external import prepare
from scripts.cpa_cache import residual
from src.cpa import evaluate, ROUTES
from src.cpa_followup import evaluate as extended


def decide_record(a, person, cfg, followup=False):
    policies, s = (extended if followup else evaluate)(a, person, cfg)
    calls = policies["full"]
    for j, peak in enumerate(a["p"]):
        before = LABELS[a["prior"][j]] if a["keep"][j] else "EXCLUDED"
        final = LABELS[calls[j]] if a["keep"][j] else "EXCLUDED"
        k = np.searchsorted(a["idx"], j)
        scores = ("",) * 17
        if k < len(a["idx"]) and a["idx"][k] == j:
            scores = (
                a["score"][k, 1],
                s["reliability"][k],
                int(s["verified"][k]),
                s["ood"][k],
                *s["probabilities"][k],
                a["bank"][k, 2],
                a["bank"][k, 7],
                s["keep_cost"][k],
                s["change_cost"][k],
                s["benefit"][k],
                s["limit"][k],
                (*ROUTES, "moderate_rr")[s["route"][k]],
            )
        yield peak, before, *scores, final


def audit(signal, fs, person, followup=False):
    cfg = read("cpa-frozen")
    split = cfg["protocol"]
    group, separator, key = person.partition("-")
    if not group or not separator or not key or person != person.strip().lower():
        raise ValueError("Expected a group identifier such as svdb-852")
    if split != protocol():
        raise ValueError("Changed inputs")
    if person == "mghdb-mgh229" or person in split["fit"] + split["calibration"] + split["risk"]:
        raise ValueError("Patient used to fit this model")
    row = grid(signal, fs, person)
    prepared = prepare(row, person)
    prepared["keep"] = row["keep"]
    a = residual(prepared, person)
    a.update(p=row["p"], keep=row["keep"])
    yield from decide_record(a, person, cfg, followup)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--leads", nargs=2)
    selection.add_argument("--single-lead", help="Repeat one physical channel for a sensitivity test")
    parser.add_argument(
        "--followup", action="store_true", help="Include the later moderate RR vote rule"
    )
    parser.add_argument(
        "--patient", required=True, help="Canonical database and group ID, for example svdb-852"
    )
    parser.add_argument("--fs", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.input.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        names = args.leads or [args.single_lead]
        if len(set(names)) != len(names) or any((reader.fieldnames or []).count(k) != 1 for k in names):
            parser.error("Provide distinct, unambiguous ECG columns")
        signal = np.asarray([[float(r[k]) for k in names] for r in reader], float)
    if not signal.size or not np.isfinite(signal).all() or not np.isfinite(args.fs) or args.fs <= 0:
        parser.error("Expected finite signals and positive sampling rate")
    if len(names) == 1:
        signal = np.repeat(signal, 2, axis=1)
        print("Single physical lead repeated for sensitivity testing.")
    rows = list(audit(signal, args.fs, args.patient, args.followup))
    if len(rows) * 60 * args.fs < 10 * len(signal):
        print(
            "Sparse peak detections. Check the input and detector coverage before interpreting this audit."
        )
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "peak_360hz",
                "previous",
                "previous_p_s",
                "rr_reliability",
                "donors_verified",
                "ood_score",
                "p_N",
                "p_S",
                "p_V",
                "p_F",
                "p_Q",
                "p_unmatched",
                "memory_density",
                "anchor_similarity",
                "keep_cost",
                "change_cost",
                "expected_saving",
                "adaptive_limit",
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
