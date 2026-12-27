"""Offline conservative multi-patient queue, optionally requiring two F reads."""

import argparse
import csv
from pathlib import Path
import numpy as np
from scripts.cb_review import load_batch, table
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.conservative_review import proposals, verified_queue, needs_second
from src.research import REPORT


def review(timelines, parent, cfg, mode, budget, answers, confirm):
    if not timelines:
        raise ValueError("Empty batch")
    streams = {}
    for k, (peaks, base, g, _) in timelines.items():
        if (
            len(peaks) != len(base)
            or (np.diff(peaks) <= 0).any()
            or not np.array_equal(base[g["ids"]], g["base"])
        ):
            raise ValueError("Ambiguous timeline")
        streams[k] = proposals(g, parent, cfg, mode)
    queue = verified_queue(streams, budget, confirm, {k: t[2] for k, t in timelines.items()})
    pending = next(queue, None)
    rows = []
    for step in range(len(answers) + 1):
        if pending is None:
            if step != len(answers):
                raise ValueError("Unexpected replies after the queue stopped")
            break
        k, j, stage = pending
        peaks, base, g, _ = timelines[k]
        i = g["ids"][j]
        peak = int(peaks[i])
        original = "REVIEW" if base[i] == 6 else "NSVFX"[base[i]]
        if stage == 1:
            rows.append([k, peak, original, "", "", 1, original])
        row = rows[-1]
        if step == len(answers):
            row[5] = stage
            break
        patient, sample, number, label = answers[step]
        if (patient, sample, number) != (k, peak, stage) or label not in set("NSVFQX"):
            raise ValueError("Expected the requested patient, peak, read number and NSVFQX label")
        row[stage + 2] = label
        row[5] = 0
        if label == "F" and (not needs_second(confirm, base[i]) or stage == 2):
            row[6] = "F"
        try:
            pending = queue.send("NSVFQX".index(label))
        except StopIteration:
            pending = None
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument(
        "--mode", choices=("economy", "conservative", "tail", "redundant"), default="conservative"
    )
    parser.add_argument("--budget", type=int, required=True)
    options = parser.add_mutually_exclusive_group()
    options.add_argument(
        "--confirm-protected",
        action="store_true",
        help="Require a second read for proposed N or V changes",
    )
    options.add_argument(
        "--confirm", action="store_true", help="Require two F replies and count both reads"
    )
    parser.add_argument("--answers", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = read("cr-frozen")
    if cfg["parent"] != digest(REPORT / "cb-frozen.json") or read("cr-summary")["frozen"] != digest(
        REPORT / "cr-frozen.json"
    ):
        raise ValueError("Changed review settings")
    verified = []
    if args.answers:
        verified = [
            (k, int(peak), int(stage), label)
            for k, peak, stage, label in table(args.answers, ["patient", "peak_360hz", "read", "label"])
        ]
    rows = review(
        load_batch(args.batch),
        read("cb-frozen"),
        cfg,
        args.mode,
        args.budget,
        verified,
        "protected" if args.confirm_protected else args.confirm,
    )
    with args.output.open("x", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["patient", "peak_360hz", "previous", "first", "second", "request_read", "decision"]
        )
        writer.writerows(rows)
    print("Next request", next(((r[0], r[1], r[5]) for r in rows if r[5]), "none"), "Research only.")


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits
    import torch

    torch.set_num_threads(1)
    with threadpool_limits(1):
        main()
