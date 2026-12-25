"""Review retained S calls and their five uncalibrated scores on one offline CSV."""

import argparse
import csv
from pathlib import Path
import numpy as np
from app.signal_io import decode_uploaded, read_signal_frame
from scripts.vf_data import retained
from scripts.vf_policy import classify, load
from src.p_region import recording
from src.pipeline import analyze_portable, load_model
from src.r_verify import evidence
from src.vf_guard import LABELS, design


def review(values, bundle):
    freeze, _, parent, models = bundle
    pred, keep = retained(values, parent, models)
    selected = keep & (pred == 1)
    result = pred.copy()
    proposed = pred.copy()
    scores = np.full((len(pred), 5), np.nan)
    if selected.any():
        x = design(values["f"], values["z"])[selected]
        p, changes = classify(x, bundle)
        scores[selected] = p
        proposed[selected] = np.where(changes["previous"], 0, 1)
        result[selected] = np.where(changes[freeze["primary"]], 0, 1)
    return pred, keep, proposed, result, scores


def compare(signal, fs, bundle):
    out = analyze_portable(signal, fs, load_model())
    peaks = out["peaks"]
    if not len(peaks):
        return []
    b = out["signal"][peaks[:, None] + np.arange(-90, 110)].astype("float32")
    x = out["features"].astype("float32")
    f, _ = recording(x, b)
    pred, keep, proposed, result, scores = review(
        dict(scores=out["scores"][:, :3], z=evidence(x, b), f=f), bundle
    )
    np.testing.assert_array_equal(pred, out["pred"])
    rows = []
    for i, peak in enumerate(peaks):
        labels = [LABELS[v[i]] if keep[i] else "removed" for v in (pred, proposed, result)]
        rows.append(
            (int(peak), LABELS[pred[i]], *labels, *["" if np.isnan(v) else v for v in scores[i]])
        )
    return rows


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
            [
                "peak_360hz",
                "production",
                "after_peak_filter",
                "previous",
                "screened",
                *["score_" + k for k in LABELS],
            ]
        )
        writer.writerows(rows)
    print(
        len(rows), "classified peaks.", sum(r[2] != r[4] for r in rows), "S to N changes. Research only."
    )
