"""Offline one-patient active review. Request one new peak per run in a verified sequence."""

import argparse
import csv
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import torch

from app.signal_io import read_signal_frame, decode_uploaded
from scripts.dc_study import signals, single_segment
from scripts.dro_report import read
from scripts.r_signals import blocks
from scripts.rs_study import load
from scripts.rs_full import segment
from scripts.tcp_external import models
from scripts.verify_assets import digest
from src.change_review import pool, review, neighbours, FOLLOW
from src.graph_review import build, review as graph_review, verify_requests
from src.diverse_review import sequence as diverse_requests
from src.portable import check_sample_rate
from src.research import REPORT


DIVERSE_MODES = {
    "diverse": "diverse",
    "diverse-adaptive": "adaptive",
    "diverse-lean": "lean",
    "diverse-outreach": "outreach",
    "diverse-capped": "capped",
}
GRAPH_MODES = {
    "graph-coverage": "coverage",
    "graph-balanced": "balanced",
    "graph": "graph",
    "graph-compact": "compact",
    "graph-broad": "broad",
}


def timeline(a, b, fs, *, graph=False):
    fs = check_sample_rate(fs)
    bundle = models()
    _, nets = load()
    parts = []
    for lo, hi in blocks(len(a), fs):
        if b is None:
            x, peaks, w, base = single_segment(a[lo:hi], fs, bundle[0])
        else:
            row, peaks = segment(a[lo:hi], b[lo:hi], fs, bundle)
            base, w, x = row["base"], row["b"], row["x"]
        if not len(peaks):
            raise ValueError("No complete beats in segment")
        parts.append(
            (peaks + round(lo * 360.0 / fs), base, *signals(w.astype("f"), x.astype("f"), nets))
        )
    peaks, base, s, wave, z = [np.concatenate(col) for col in zip(*parts, strict=True)]
    data = pool(base, s, wave, z)
    if graph:
        return peaks, base, build(base, wave, data), None
    return peaks, base, data, neighbours(data, base, wave)


def render(timeline, mode, verified):
    peaks, base, data, near = timeline
    cfg = read("dc-frozen")
    if cfg["parent"] != digest(REPORT / "rs-frozen.json"):
        raise ValueError("Changed parent")
    if mode in GRAPH_MODES or mode in DIVERSE_MODES:
        policy = read("gr-frozen")
        if policy["parent"] != digest(REPORT / "dc-frozen.json"):
            raise ValueError("Changed graph comparator")
        if mode in DIVERSE_MODES:
            cfg = read("ds-frozen")
            if cfg["parent"] != digest(REPORT / "gr-frozen.json"):
                raise ValueError("Changed diversity comparator")
            stream = diverse_requests(data, cfg, DIVERSE_MODES[mode])
            accepted, pending = verify_requests(stream, data["ids"], peaks, verified)
        else:
            accepted, pending = graph_review(data, policy, GRAPH_MODES[mode], peaks, verified)
    else:
        accepted, pending = review(data, cfg["rule"], mode, peaks, verified, near)
    answered = dict(verified)
    for i, peak in enumerate(peaks):
        original = "REVIEW" if base[i] == 6 else "NSVFX"[base[i]]
        yield [
            int(peak),
            original,
            answered.get(peak, ""),
            int(i == pending),
            "F" if i in accepted else original,
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--column", required=True)
    parser.add_argument("--second-column")
    parser.add_argument("--fs", type=float, required=True)
    parser.add_argument(
        "--mode",
        choices=("active", "sensitive", "compact", *FOLLOW, *GRAPH_MODES, *DIVERSE_MODES),
        default="active",
    )
    parser.add_argument("--answers", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    frame = read_signal_frame(decode_uploaded(args.input.read_bytes()))
    if args.column not in frame or (
        args.second_column is not None
        and (args.second_column == args.column or args.second_column not in frame)
    ):
        parser.error("Choose distinct synchronized ECG columns in mV")
    a = frame[args.column].to_numpy(dtype=float)
    b = None if args.second_column is None else frame[args.second_column].to_numpy(dtype=float)
    verified = []
    if args.answers:
        with args.answers.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != ["peak_360hz", "label"]:
                parser.error("Expected peak_360hz,label in review order")
            verified = [(int(t["peak_360hz"]), t["label"]) for t in reader]
    rows = list(
        render(
            timeline(a, b, args.fs, graph=args.mode in GRAPH_MODES or args.mode in DIVERSE_MODES),
            args.mode,
            verified,
        )
    )
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["peak_360hz", "previous", "answer", "request_review", "decision"])
        writer.writerows(rows)
    print("Next peak", next((r[0] for r in rows if r[3]), "none"), "Research only.")


if __name__ == "__main__":
    torch.set_num_threads(1)
    with threadpool_limits(1):
        main()
