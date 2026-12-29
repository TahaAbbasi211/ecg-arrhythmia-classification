"""Run the patient-adapted prototype S/V audit on a two-lead recording."""

import argparse
import csv
from pathlib import Path
import numpy as np
from scripts.dro_report import read
from scripts.pv_review import LABELS
from scripts.tcr_tail import grid
from scripts.lsb_train import protocol
from scripts.ccm_cache import source
from src.ccm_memory import residual as memory
from scripts.hba_cache import residual as earlier
from scripts.sme_cache import residual
from scripts.lsb_cache import residual as remaining
from src.lsb import evaluate, ROUTES


def decide_record(a, cfg):
    policies, s = evaluate(a, cfg)
    for j, peak in enumerate(a["p"]):
        before = LABELS[a["prior"][j]] if a["keep"][j] else "EXCLUDED"
        final = LABELS[policies["full"][j]] if a["keep"][j] else "EXCLUDED"
        k = np.searchsorted(a["idx"], j)
        scores = ("",) * 16
        if k < len(a["idx"]) and a["idx"][k] == j:
            scores = (
                a["prob"][k, 1],
                s["adapted"][k, 1],
                s["margin"][k],
                *s["probabilities"][k],
                a["bank"][k, 2],
                a["bank"][k, 7],
                s["keep_cost"][k],
                s["change_cost"][k],
                s["benefit"][k],
                cfg["limit"],
                ROUTES[s["route"][k]],
            )
        yield peak, before, *scores, final


def audit(signal, fs, person):
    cfg = read("lsb-frozen")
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
    a["keep"] = row["keep"]
    a = memory(a, person, source())
    a["keep"] = row["keep"]
    a = remaining(a, person)
    a.update(p=row["p"], keep=row["keep"])
    yield from decide_record(a, cfg)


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
                "shifted_p_s",
                "prototype_margin",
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
                "initial_limit",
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
