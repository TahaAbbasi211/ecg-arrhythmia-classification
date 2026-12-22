"""Fresh European ST-T evaluation. Score only the precommitted model and reference."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile
import time

import numpy as np
from threadpoolctl import threadpool_limits
import wfdb

from scripts.s_data import detector_inputs, references
from scripts.s_guard import aggregate
from scripts.s_incart import check_files
from scripts.s_select import counts
from scripts.verify_assets import verify, digest
from src import pipeline, portable, batch
from src.datasets import spec
from src.p_decision import decide, protected_score
from src.p_region import recording
from src.research import REPORT, RUN, save


def patient_map(records):
    # PhysioNet European ST-T data description. e0120 is absent from RECORDS.
    groups = [
        (118, 119, 121, 122),
        (123, 124, 125, 126),
        (129, 133),
        (136, 139),
        (147, 148),
        (154, 155),
        (162, 163),
    ]
    out = {k: k for k in records}
    for group in groups:
        for i in group:
            key = f"e{i:04d}"
            if key not in out:
                raise ValueError("Missing linked record")
            out[key] = f"e{group[0]:04d}"
    if len(out) != 90 or len(set(out.values())) != 79:
        raise ValueError("Unexpected European ST-T subjects")
    return out


def prepare(handle, cfg, wait):
    model = pipeline.load_model()
    channels = {}
    for key in cfg["records"]:
        check_files(cfg, key, wait)
        r = wfdb.rdrecord(str(Path(cfg["path"]) / key))
        if r.fs != 250:
            raise ValueError(key)
        # Lead II when available, otherwise the first signal. No lead selection by outcome.
        lead = next((r.sig_name.index(s) for s in ("MLII", "II") if s in r.sig_name), 0)
        channels[key] = r.sig_name[lead]
        signal = portable.to_360hz(portable.sanitize_signal(r.p_signal[:, lead], r.fs), r.fs)
        x, centers, beats = detector_inputs(signal)
        scores = batch.predict(model["model"], x)[:, :3] * model["decision_weights"][:3]
        f, wave = recording(x.astype("float32"), beats.astype("float32"))
        for arr in (centers, scores, f, wave):
            np.save(handle, arr, allow_pickle=False)
        print("Prepared", key, flush=True)
    handle.seek(0)
    return channels


def evaluate(handle, cfg, channels, mapping, wait):
    import torch
    from src.p_hybrid import predict

    torch.set_num_threads(2)
    manifest = RUN / "p-locked.json"
    end = time.monotonic() + wait
    while not manifest.exists() and time.monotonic() < end:
        time.sleep(2)
    freeze = json.loads(manifest.read_text())
    artifact = RUN / "p-frozen.pt"
    if (
        hashlib.sha256(artifact.read_bytes()).hexdigest() != freeze["sha256"]
        or digest(Path("export/ecg_model_v3.json")) != freeze["baseline"]
        or freeze != json.loads((REPORT / "p-frozen.json").read_text())
    ):
        raise ValueError("Frozen experiment changed")
    states = torch.load(artifact, map_location="cpu", weights_only=True)
    groups = {}
    symbols = Counter()
    for key in cfg["records"]:
        centers, scores, f, wave = [np.load(handle, allow_pickle=False) for _ in range(4)]
        prob = np.mean([predict(state, wave, f[:, : state["width"]]) for state in states], axis=0)
        base = scores.argmax(1)
        guarded = protected_score(scores, prob, f, freeze["qrs_floor"])
        new = decide(scores, guarded, freeze["setting"])
        np.testing.assert_array_equal(base == 2, new == 2)
        ann = wfdb.rdann(str(Path(cfg["path"]) / key), "atr")
        symbols.update(ann.symbol)
        idx = [i for i, s in enumerate(ann.symbol) if s in pipeline.AAMI_MAP]
        a = np.rint(ann.sample[idx] * 360.0 / cfg["fs"]).astype(int)
        labels = np.array(["NSVFQ".index(pipeline.AAMI_MAP[ann.symbol[i]]) for i in idx])
        y, missed = references(centers, a, labels)
        row = groups.setdefault(mapping[key], {})
        for name, p in (("reference", base), ("candidate", new)):
            for mode, cm in counts(y, p, missed).items():
                row.setdefault(name, {}).setdefault(mode, np.zeros_like(cm))
                row[name][mode] += cm
    result = aggregate(groups)
    result.update(freeze=freeze, record_to_patient=mapping, channels=channels, symbols=dict(symbols))
    save(REPORT / "p-edb.json", result)
    print("Complete", result["passed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait", type=int, default=0)
    args = parser.parse_args()
    cfg = spec("edb")
    mapping = patient_map(cfg["records"])
    verify()
    with threadpool_limits(2), tempfile.TemporaryFile() as temp:
        channels = prepare(temp, cfg, args.wait)
        evaluate(temp, cfg, channels, mapping, args.wait)
