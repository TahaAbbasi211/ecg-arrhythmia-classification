"""Compare V/F research labels offline on one ECG column in mV."""

import argparse
import csv
from pathlib import Path
import numpy as np
import torch

from app.signal_io import decode_uploaded, read_signal_frame
from scripts.vf_policy import load as load_parent
from scripts.vft_evaluate import infer, load
from src import batch
from src.fusion import qrs_features
from src.p_region import recording
from src.pipeline import analyze_portable, load_model
from src.r_verify import evidence
from src.vf_guard import design
from src.vft_decision import blend


def compare(signal, fs, bundle, tree):
    out = analyze_portable(signal, fs, load_model())
    peaks = out["peaks"]
    if not len(peaks):
        return []
    b = out["signal"][peaks[:, None] + np.arange(-90, 110)].astype("float32")
    x = out["features"].astype("float32")
    f, _ = recording(x, b)
    z = evidence(x, b)
    vf = batch.predict(tree, design(f, z))[:, :5]
    pred, ids, scores = infer(vf, b, qrs_features(b, z), bundle)
    primary = bundle[0]["primary"]
    alpha = bundle[0]["rules"][primary][2]
    combined = dict(zip(ids, blend(scores[primary], vf[ids], alpha), strict=True))
    return [
        (
            int(t),
            "NSV"[out["pred"][i]],
            "NSVFX"[pred["reference"][i]],
            "NSVFX"[pred["cnn"][i]],
            "NSVFX"[pred[primary][i]],
            combined.get(i),
        )
        for i, t in enumerate(peaks)
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--column", required=True)
    parser.add_argument("--fs", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    frame = read_signal_frame(decode_uploaded(args.input.read_bytes()))
    if args.column not in frame:
        parser.error("Column not found")
    torch.set_num_threads(1)
    rows = compare(frame[args.column].to_numpy(dtype=float), args.fs, load(), load_parent()[1])
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["peak_360hz", "production", "five_class", "cnn", "hybrid", "hybrid_F_score"])
        writer.writerows(rows)
    print(
        len(rows),
        "classified events.",
        sum(r[2] != r[4] for r in rows),
        "hybrid changes. Research only.",
    )
