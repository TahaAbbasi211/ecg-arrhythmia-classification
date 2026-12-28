"""Run the morphology and risk S/V audit on a two-lead recording."""

import argparse
import csv
from pathlib import Path
import numpy as np
from scripts.dro_report import read
from scripts.mst_signal import prepare
from scripts.pv_review import LABELS
from scripts.cpr_cache import residual
from scipy.special import expit
from scripts.cpr_review import ranks
from src.mar import design, parent, retrieve, decide
from src.mar_guard import guarded

ROUTES = ("hold", "repeated", "match", "exploratory_local")


def audit(inputs, person):
    cfg = read("mar-frozen")
    split = cfg["protocol"]
    if person in split["bank"] + split["score"] + split["risk"]:
        raise ValueError("Use a patient outside all model and risk cohorts")
    domain, separator, key = person.partition("-")
    if not domain or not separator or not key or person != person.strip().lower():
        raise ValueError("Expected a group identifier such as svdb-852")
    a = residual(*(inputs[k] for k in ("prior", "keep", "idx", "x", "w")))
    prev = read("cpr-frozen")
    keep = inputs["keep"]
    before, idx, x, p, old, retr, h = parent(a["prior"], keep, a["idx"], a["x"], a["prob"], person, prev)
    m = retrieve(x, person, prev["bank"])
    model = cfg["models"]["full"]
    q = expit(design(p, retr, m, "full") @ model["weights"])
    limit = model["limit"]
    _, locked = decide(before, keep, idx, x, h, m, q, limit)
    updated, route = guarded(before, keep, idx, x, h, m, p, q, limit)
    rank = ranks(q)
    scores = {
        i: (old[j], q[j], m[j, 0, 1], m[j, 2, 1], limit, rank[j], int(locked[j] > 0), ROUTES[route[j]])
        for j, i in enumerate(idx)
    }
    for j, peak in enumerate(inputs["p"]):
        prior = LABELS[before[j]] if keep[j] else "EXCLUDED"
        final = LABELS[updated[j]] if keep[j] else "EXCLUDED"
        yield peak, prior, *scores.get(j, ("",) * 8), final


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
                "recalibrated_p_s",
                "morphology_s_v",
                "refined_s_v",
                "limit",
                "rank",
                "initial_flag",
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
