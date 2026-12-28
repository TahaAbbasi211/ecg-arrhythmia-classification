"""Run the cross-patient S/V audit on a two-lead recording."""

import argparse
import csv
from pathlib import Path
import numpy as np
from scripts.dro_report import read
from scripts.mst_signal import prepare
from scripts.pv_review import LABELS
from scripts.cpr_cache import residual
from src.cpr import evidence, probability
from src.cpr_guard import guarded

ROUTES = ("hold", "repeat", "timing", "separated")


def ranks(scores):
    order = np.argsort(-scores, kind="stable")
    return np.argsort(order) + 1


def audit(inputs, person):
    cfg = read("cpr-frozen")
    groups = cfg["protocol"]["groups"]
    if person in groups["fit"] or person in groups["calibrate"]:
        raise ValueError("This research export requires a patient outside fitting and calibration")
    domain, separator, key = person.partition("-")
    if not domain or not separator or not key or person != person.strip().lower():
        raise ValueError("Expected a group identifier such as svdb-852")
    a = residual(*(inputs[k] for k in ("prior", "keep", "idx", "x", "w")))
    prior, idx, x, p = [a[k] for k in ("prior", "idx", "x", "prob")]
    keep = inputs["keep"]
    h = evidence(x, p, np.repeat(person, len(idx)), cfg["bank"])
    q = probability(h, "full", cfg["heads"]["full"], domain)
    updated, r = guarded(prior, keep, idx, x, h, q)
    retrieval = probability(h, "retrieval", cfg["heads"]["retrieval"], domain)
    a_rank, r_rank = ranks(q), ranks(retrieval)
    scores = {
        i: (p[j], q[j], h[j, 1], h[j, 3], a_rank[j], retrieval[j], r_rank[j], ROUTES[r[j]])
        for j, i in enumerate(idx)
    }
    for j, peak in enumerate(inputs["p"]):
        before = LABELS[prior[j]] if keep[j] else "EXCLUDED"
        after = LABELS[updated[j]] if keep[j] else "EXCLUDED"
        yield peak, before, *scores.get(j, ("",) * 8), after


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
                "multiscale",
                "incoming_p_s",
                "adaptive_p_s",
                "retrieval_s_v",
                "prototype_s_v",
                "adaptive_rank",
                "retrieval_p_s",
                "retrieval_rank",
                "route",
                "decision",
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
