"""Local paired labels for a single CSV lead, using a frozen research model."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

from app.signal_io import decode_uploaded, read_signal_frame
from scripts.verify_assets import digest
from src import batch
from src.p_decision import decide, protected_score
from src.p_region import recording
from src.pipeline import analyze_portable, load_model
from src.research import REPORT, RUN


def load_research(name="blend"):
    if name in ("rr_tree", "p_tree"):
        manifest = json.loads((REPORT / "p-control-exports.json").read_text())[name]
        path = RUN / f"p-{name}.json"
        if (
            digest(path) != manifest["sha256"]
            or digest(Path("export/ecg_model_v3.json")) != manifest["baseline"]
        ):
            raise ValueError("Check HGB control and baseline hashes")
        payload = json.loads(path.read_text())
        return payload, None
    if name != "blend":
        raise ValueError("Unknown research model")
    import torch

    torch.set_num_threads(2)
    manifest = json.loads((REPORT / "p-frozen.json").read_text())
    path = RUN / "p-frozen.pt"
    if (
        digest(Path("export/ecg_model_v3.json")) != manifest["baseline"]
        or hashlib.sha256(path.read_bytes()).hexdigest() != manifest["sha256"]
    ):
        raise ValueError("Check frozen HGB and neural model hashes")
    return manifest, torch.load(path, map_location="cpu", weights_only=True)


def compare(signal, rate, manifest, states):
    result = analyze_portable(signal, rate, load_model())
    peaks = result["peaks"]
    if not len(peaks):
        return []
    b = result["signal"][peaks[:, None] + np.arange(-90, 110)]
    f, wave = recording(result["features"].astype("float32"), b.astype("float32"))
    if states is None:
        model = manifest["model"]
        prob = batch.predict(model, f[:, : model["feature_count"]])[:, 1]
    else:
        from src.p_hybrid import predict

        prob = np.mean([predict(state, wave, f[:, : state["width"]]) for state in states], axis=0)
    scores = result["scores"][:, :3]
    controlled = protected_score(scores, prob, f, manifest["qrs_floor"])
    candidate = decide(scores, controlled, manifest["setting"])
    base = result["pred"]
    np.testing.assert_array_equal(base == 2, candidate == 2)
    return [
        (int(peak), "NSV"[ref], "NSV"[new])
        for peak, ref, new in zip(peaks, base, candidate, strict=True)
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--column", required=True, help="Single ECG lead in mV")
    parser.add_argument("--fs", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=["blend", "p_tree", "rr_tree"], default="blend")
    args = parser.parse_args()
    frame = read_signal_frame(decode_uploaded(args.input.read_bytes()))
    if args.column not in frame:
        parser.error("Column not found")
    rows = compare(frame[args.column].to_numpy(dtype=float), args.fs, *load_research(args.model))
    with args.output.open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["peak_360hz", "production", "experimental"])
        writer.writerows(rows)
    print(len(rows), "classified beats,", sum(b != c for _, b, c in rows), "changes. Research only.")
