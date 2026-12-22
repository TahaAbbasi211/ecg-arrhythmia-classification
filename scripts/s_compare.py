"""Compare archived and experimental N/S labels on one local CSV. Research only."""

import argparse
import csv
from pathlib import Path
import numpy as np

from app.signal_io import decode_uploaded, read_signal_frame
from scripts.s_validate import load_frozen
from src.pipeline import analyze_portable, load_model
from src.s_specialist import GUARD, ROBUST_GUARD, second_opinion


def compare(signal, fs, info, payload, setting=GUARD):
    out = analyze_portable(signal, fs, load_model())
    base = out["pred"]
    if not len(base):
        return []
    candidate = second_opinion(payload, info["config"], out["features"], out["scores"], setting)
    np.testing.assert_array_equal(candidate == 2, base == 2)
    return [
        (int(peak), "NSV"[ref], "NSV"[new])
        for peak, ref, new in zip(out["peaks"], base, candidate, strict=True)
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--column", required=True, help="Single ECG lead in mV")
    parser.add_argument("--fs", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New file for paired labels")
    parser.add_argument("--robust", action="store_true", help="Secondary DS1 sensitivity setting")
    args = parser.parse_args()
    frame = read_signal_frame(decode_uploaded(args.input.read_bytes()))
    if args.column not in frame:
        parser.error("Column not found")
    rows = compare(
        frame[args.column].to_numpy(dtype=float),
        args.fs,
        *load_frozen(),
        setting=ROBUST_GUARD if args.robust else GUARD,
    )
    with args.output.open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["peak_360hz", "production", "experimental"])
        writer.writerows(rows)
    print(len(rows), "classified beats,", sum(b != c for _, b, c in rows), "changes. Research only.")
