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


def compare(signal, fs, bundle, tree, contrastive=None, gate=None):
    if gate is not None and contrastive is None:
        raise ValueError("Both experts are required")
    out = analyze_portable(signal, fs, load_model())
    peaks = out["peaks"]
    if not len(peaks):
        return []
    b = out["signal"][peaks[:, None] + np.arange(-90, 110)].astype("float32")
    x = out["features"].astype("float32")
    f, _ = recording(x, b)
    z = evidence(x, b)
    vf = batch.predict(tree, design(f, z))[:, :5]
    qrs = qrs_features(b, z)
    pred, ids, scores = infer(vf, b, qrs, bundle)
    primary = bundle[0]["primary"]
    alpha = bundle[0]["rules"][primary][2]
    combined = dict(zip(ids, blend(scores[primary], vf[ids], alpha), strict=True))
    rows = [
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
    if contrastive is None:
        return rows
    from scripts.vfc_evaluate import infer as contrast_infer

    labels, eligible, pair = contrast_infer(vf, b, qrs, contrastive)
    np.testing.assert_array_equal(eligible, ids)
    np.testing.assert_array_equal(labels["reference"], pred["reference"])
    decision = labels[contrastive[0]["primary"]]
    weight = contrastive[0]["rule"][2]
    a, c = [dict(zip(ids, blend(pair[k], vf[ids], weight), strict=True)) for k in ("full", "replicate")]
    rows = [row + ("NSVFX"[decision[i]], a.get(i), c.get(i)) for i, row in enumerate(rows)]
    if gate is None:
        return rows
    from src.vf_moe import inputs, route

    block = inputs(
        vf[ids], scores["sequence"], scores["replicate"], pair["full"], pair["replicate"], gate["rules"]
    )
    np.testing.assert_array_equal(block["hybrid"], pred[primary][ids])
    np.testing.assert_array_equal(block["c"], decision[ids])
    variants, details = route(block, fs, gate)
    labels = pred["reference"].copy()
    labels[ids] = variants["moe"]
    sources = dict(zip(ids, details["source"], strict=True))
    quartiles = dict(
        zip(
            ids[details["disputed"]],
            zip(details["low"], details["median"], details["high"], strict=True),
            strict=True,
        )
    )
    return [
        row + ("NSVFX"[labels[i]], sources.get(i, "fixed"), *quartiles.get(i, (None, None, None)))
        for i, row in enumerate(rows)
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--column", required=True)
    parser.add_argument("--fs", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--contrastive", action="store_true", help="Append agreement label and both F scores"
    )
    parser.add_argument(
        "--moe", action="store_true", help="Include both experts, routing and F support quartiles"
    )
    args = parser.parse_args()
    frame = read_signal_frame(decode_uploaded(args.input.read_bytes()))
    if args.column not in frame:
        parser.error("Column not found")
    torch.set_num_threads(1)
    headers = ["peak_360hz", "production", "five_class", "cnn", "hybrid", "hybrid_F_score"]
    contrastive = None
    gate = None
    if args.contrastive or args.moe:
        from scripts.vfc_evaluate import load as contrast_load

        contrastive = contrast_load()
        headers.extend(["contrastive", "F_score_42", "F_score_73"])
    if args.moe:
        from scripts.vfm_evaluate import load_gate

        gate = load_gate()
        headers.extend(["moe", "route", "gate_F_q25", "gate_F_q50", "gate_F_q75"])
    rows = compare(
        frame[args.column].to_numpy(dtype=float), args.fs, load(), load_parent()[1], contrastive, gate
    )
    with args.output.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(rows)
    print(
        len(rows),
        "classified events.",
        sum(r[2] != r[4] for r in rows),
        "hybrid changes. Research only.",
    )
    if contrastive is not None:
        print(sum(r[2] != r[6] for r in rows), "contrastive changes from five-class labels.")
    if gate is not None:
        print(sum(r[2] != r[9] for r in rows), "mixture changes from five-class labels.")
