"""Offline shared-budget review. Use one pseudonymous recording per patient."""

import argparse
import csv
from pathlib import Path
import re
import numpy as np
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.bandit_review import offers, schedule
from src.research import REPORT


def review(timelines, cfg, mode, budget, answers):
    """Emit only requested beats. A positive decision needs its own explicit F reply."""
    if not timelines:
        raise ValueError("Empty patient list")
    streams = {}
    for key, (peaks, base, g, _) in timelines.items():
        if (
            len(peaks) != len(base)
            or (np.diff(peaks) <= 0).any()
            or not np.array_equal(base[g["ids"]], g["base"])
        ):
            raise ValueError("Ambiguous timeline")
        streams[key] = offers(g, cfg, mode)
    queue = schedule(streams, budget)
    pending = next(queue, None)
    rows = []
    for step in range(len(answers) + 1):
        if pending is None:
            if step != len(answers):
                raise ValueError("Unexpected answers after stop")
            break
        k, j = pending
        peaks, base, g, _ = timelines[k]
        i = g["ids"][j]
        peak = int(peaks[i])
        original = "REVIEW" if base[i] == 6 else "NSVFX"[base[i]]
        if step == len(answers):
            rows.append((k, peak, original, "", 1, original))
            break
        key, sample, label = answers[step]
        if (key, sample) != (k, peak) or label not in set("NSVFQX"):
            raise ValueError("Expected the next patient, requested peak and NSVFQX answer")
        rows.append((k, peak, original, label, 0, "F" if label == "F" else original))
        try:
            pending = queue.send("NSVFQX".index(label))
        except StopIteration:
            pending = None
    return rows


def table(file, fields):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != fields:
            raise ValueError("Expected " + ",".join(fields))
        return list(reader)


def load_batch(file):
    from app.signal_io import decode_uploaded, read_signal_frame
    from scripts.dc_review import timeline

    timelines = {}
    paths = set()
    for key, name, first, second, rate in table(file, ["patient", "file", "lead", "second", "fs"]):
        path = (file.parent / name).resolve(strict=True)
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", key) or key in timelines or path in paths:
            raise ValueError("Use a unique pseudonym and file per patient")
        paths.add(path)
        frame = read_signal_frame(decode_uploaded(path.read_bytes()))
        if first not in frame or (second and (second == first or second not in frame)):
            raise ValueError("Choose distinct synchronized ECG columns in mV")
        a = frame[first].to_numpy(dtype=float)
        b = frame[second].to_numpy(dtype=float) if second else None
        timelines[key] = timeline(a, b, float(rate), graph=True)
    return timelines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--mode", choices=("bandit", "frugal", "reserve", "economy"), default="bandit")
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--answers", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = read("cb-frozen")
    if (
        cfg["parent"] != digest(REPORT / "ds-frozen.json")
        or digest(REPORT / "cb-frozen.json") != read("cb-summary")["frozen"]
    ):
        raise ValueError("Changed bandit settings")
    verified = []
    if args.answers:
        verified = [
            (k, int(peak), y) for k, peak, y in table(args.answers, ["patient", "peak_360hz", "label"])
        ]
    rows = review(load_batch(args.batch), cfg, args.mode, args.budget, verified)
    with args.output.open("x", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["patient", "peak_360hz", "previous", "answer", "request_review", "decision"])
        writer.writerows(rows)
    print("Next request", next((r[:2] for r in rows if r[4]), "none"), "Research only.")


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits
    import torch

    torch.set_num_threads(1)
    with threadpool_limits(1):
        main()
