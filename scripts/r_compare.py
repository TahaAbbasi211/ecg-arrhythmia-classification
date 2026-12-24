"""Review the two frozen confirmation policies on an offline single-lead CSV."""

import argparse
import csv
from pathlib import Path
import numpy as np
from app.signal_io import decode_uploaded, read_signal_frame
from scripts.r_inference import load, decisions
from src.p_region import recording
from src.pipeline import analyze_portable, load_model
from src.r_verify import evidence


def compare(signal, fs, freeze, models, classifier="base"):
    if classifier not in ("base", "rr_tree", "p_tree"):
        raise ValueError("Invalid classifier")
    out = analyze_portable(signal, fs, load_model())
    peaks = out["peaks"]
    if not len(peaks):
        return []
    b = out["signal"][peaks[:, None] + np.arange(-90, 110)].astype("float32")
    x = out["features"].astype("float32")
    f, _ = recording(x, b)
    values = dict(scores=out["scores"][:, :3], z=evidence(x, b), f=f)
    paths = decisions(values, freeze, models)
    np.testing.assert_array_equal(paths["base-none"][0], out["pred"])
    pred, remove = paths[f"{classifier}-S"]
    _, broad = paths[f"{classifier}-all"]
    return [
        (int(t), "NSV"[ref], "NSV"[label], bool(s), bool(all_labels))
        for t, ref, label, s, all_labels in zip(peaks, out["pred"], pred, remove, broad, strict=True)
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--column", required=True)
    parser.add_argument("--fs", type=float, required=True)
    parser.add_argument("--classifier", choices=["base", "rr_tree", "p_tree"], default="base")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    frame = read_signal_frame(decode_uploaded(args.input.read_bytes()))
    if args.column not in frame:
        parser.error("Column not found")
    rows = compare(frame[args.column].to_numpy(dtype=float), args.fs, *load(), args.classifier)
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["peak_360hz", "production", "before_confirmation", "remove_S_only", "remove_broad"]
        )
        writer.writerows(rows)
    print(
        len(rows),
        "classified peaks.",
        sum(r[3] for r in rows),
        "S-only removals.",
        sum(r[4] for r in rows),
        "broad removals. Research only.",
    )
