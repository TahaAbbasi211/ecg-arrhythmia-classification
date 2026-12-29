"""Run the patient-balanced S/V audit on a two-lead recording."""

import argparse
import csv
from pathlib import Path
import numpy as np
from scripts.dro_report import read
from scripts.mst_signal import prepare
from scripts.pv_review import LABELS
from scripts.cpr_cache import residual
from scripts.piv_cache import prepare as remaining
from scripts.pbd_cache import residual as candidates
from scripts.pbd_train import protocol
from src.pbd import infer, apply
from src.pbd_guard import guarded, ROUTES


def decide_record(a, person, model):
    q, r, h = infer(a, person, model)
    _, locked = apply(a, q, r, model["limit"])
    updated, route = guarded(a, q, r, h, model["limit"])
    scores = {
        i: (
            a["prob"][j],
            q[j],
            *h[j],
            int(locked[j] > 0),
            ROUTES[route[j]],
        )
        for j, i in enumerate(a["idx"])
    }
    for j, peak in enumerate(a["p"]):
        before = LABELS[a["prior"][j]] if a["keep"][j] else "EXCLUDED"
        final = LABELS[updated[j]] if a["keep"][j] else "EXCLUDED"
        yield peak, before, *scores.get(j, ("",) * 6), final


def audit(inputs, person):
    cfg = read("pbd-frozen")
    split = cfg["protocol"]
    group, separator, key = person.partition("-")
    if not group or not separator or not key or person != person.strip().lower():
        raise ValueError("Expected a group identifier such as svdb-852")
    if split != protocol():
        raise ValueError("Changed inputs")
    excluded = split["fit"] + split["calibration"]
    if person in excluded:
        raise ValueError("Patient used to fit this model")
    grid = residual(*(inputs[k] for k in ("prior", "keep", "idx", "x", "w")))
    grid["keep"] = inputs["keep"]
    a = remaining(grid, person, read("cpr-frozen"))
    a["p"] = inputs["p"]
    row = candidates(a, person)
    row.update(p=inputs["p"], keep=inputs["keep"])
    yield from decide_record(row, person, cfg["models"]["full"])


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
    rows = list(audit(prepare(signal, args.fs), args.patient))
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "peak_360hz",
                "previous",
                "previous_p_s",
                "p_s",
                "metric_s_other",
                "metric_s_v",
                "locked_flag",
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
