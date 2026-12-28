"""Run the experimental automatic S/V audit on a two-lead recording."""

import argparse
import csv
from pathlib import Path
import numpy as np
from scripts.dro_report import read
from scripts.mst_signal import prepare
from scripts.pv_review import LABELS
from src.mst_guard import guarded

ROUTES = ("hold", "distinct", "rhythm", "supported")


def audit(inputs):
    from src.mst_model import predict, restore

    model = read("mst-frozen")["models"]["full"]
    models = [restore(state) for state in model["family"]]
    prior, keep, idx, x = [inputs[k] for k in ("prior", "keep", "idx", "x")]
    z = predict(inputs["w"], x, models, model["center"], model["scale"])
    updated, p, sd, r = guarded(prior, keep, idx, x, z, model["calibration"])
    scores = {i: (a, b, ROUTES[c]) for i, a, b, c in zip(idx, p, sd, r, strict=True)}
    for j, peak in enumerate(inputs["p"]):
        before = LABELS[prior[j]] if keep[j] else "EXCLUDED"
        after = LABELS[updated[j]] if keep[j] else "EXCLUDED"
        yield peak, before, *scores.get(j, ("", "", "")), after


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--leads", nargs=2, required=True)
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
    rows = list(audit(prepare(signal, args.fs)))
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["peak_360hz", "prior", "p_s", "log_odds_sd", "route", "decision"])
        writer.writerows(rows)
    print(len(rows), "detections,", sum(row[1] != row[-1] for row in rows), "changes. Research only.")


if __name__ == "__main__":
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(1)
    with threadpool_limits(1):
        main()
