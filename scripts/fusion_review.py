"""Write a research CSV preserving original labels alongside F flags and S proposals."""

import argparse
import csv
from pathlib import Path
import numpy as np
from app.signal_io import decode_uploaded, read_signal_frame
from scripts.fusion_replay import infer, load
from scripts.fusion_score import changes
from scripts.ns_inference import specialize
from src.p_region import recording
from src.pipeline import analyze_portable, load_model
from src.r_verify import evidence


def review(values, b, bundle):
    freeze, _, (_, _, parent, models) = bundle
    pred, keep, x, vf, scores = infer(values, b, bundle)
    primary = freeze["primary"]
    p = scores[primary]
    ids = (pred == 1) & keep
    previous = pred.copy()
    screened = pred.copy()
    if ids.any():
        proposed = specialize(x[ids, :133], parent, models)["consensus"] == 0
        masks = changes(proposed, vf[ids], p[ids], freeze["limit"])
        previous[ids] = np.where(masks["previous"], 0, 1)
        screened[ids] = np.where(masks["screened"], 0, 1)
    return pred, keep, previous, screened, p, p >= freeze["thresholds"][primary]


def compare(signal, fs, bundle):
    out = analyze_portable(signal, fs, load_model())
    peaks = out["peaks"]
    if not len(peaks):
        return []
    b = out["signal"][peaks[:, None] + np.arange(-90, 110)].astype("float32")
    x = out["features"].astype("float32")
    f, _ = recording(x, b)
    values = dict(scores=out["scores"][:, :3], f=f, z=evidence(x, b))
    pred, keep, previous, screened, p, flag = review(values, b, bundle)
    np.testing.assert_array_equal(pred, out["pred"])
    return [
        (
            int(t),
            "NSV"[pred[i]],
            "NSV"[previous[i]] if keep[i] else "removed",
            "NSV"[screened[i]] if keep[i] else "removed",
            float(p[i]),
            int(flag[i]),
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
    rows = compare(frame[args.column].to_numpy(dtype=float), args.fs, load())
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["peak_360hz", "production", "previous_guard", "experimental", "fusion_score", "review_F"]
        )
        writer.writerows(rows)
    print(len(rows), "classified events.", sum(r[-1] for r in rows), "flags. Research only.")
