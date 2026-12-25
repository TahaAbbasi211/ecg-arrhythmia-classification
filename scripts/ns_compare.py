"""Review the conservative peak filter and the N/S research policy on a CSV lead."""

import argparse
import csv
from pathlib import Path
import numpy as np
from app.signal_io import decode_uploaded, read_signal_frame
from scripts.ns_inference import load, decisions
from src.p_region import recording
from src.pipeline import analyze_portable, load_model
from src.r_verify import evidence


def compare(signal, fs, freeze, models, policy):
    if policy not in freeze["settings"]:
        raise ValueError("Unknown frozen policy")
    out = analyze_portable(signal, fs, load_model())
    peaks = out["peaks"]
    if not len(peaks):
        return []
    b = out["signal"][peaks[:, None] + np.arange(-90, 110)].astype("float32")
    x = out["features"].astype("float32")
    f, _ = recording(x, b)
    paths, remove = decisions(dict(scores=out["scores"][:, :3], z=evidence(x, b), f=f), freeze, models)
    np.testing.assert_array_equal(paths["reference"], out["pred"])
    return [
        (int(t), "NSV"[ref], "removed" if flag else "NSV"[ref], "removed" if flag else "NSV"[label])
        for t, ref, flag, label in zip(peaks, out["pred"], remove, paths[policy], strict=True)
    ]


if __name__ == "__main__":
    freeze, models = load()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--column", required=True)
    parser.add_argument("--fs", type=float, required=True)
    parser.add_argument("--policy", choices=list(freeze["settings"]), default=freeze["primary"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    frame = read_signal_frame(decode_uploaded(args.input.read_bytes()))
    if args.column not in frame:
        parser.error("Column not found")
    rows = compare(frame[args.column].to_numpy(dtype=float), args.fs, freeze, models, args.policy)
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["peak_360hz", "production", "after_peak_filter", args.policy])
        writer.writerows(rows)
    print(
        len(rows), "classified peaks.", sum(r[2] != r[3] for r in rows), "S to N changes. Research only."
    )
