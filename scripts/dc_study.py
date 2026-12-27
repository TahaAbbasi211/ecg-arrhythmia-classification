"""Build label-blind patient candidate pools and separately log reference answers."""

import argparse
import json
import numpy as np
from threadpoolctl import threadpool_limits
import torch
import wfdb
from scripts.dc_fetch import DB, SOURCE
from scripts.dro_report import read
from scripts.mlf_data import ROOT, fetch
from scripts.mlf_freeze import events
from scripts.mlf_prepare import raw
from scripts.r_signals import blocks
from scripts.rs_study import load, infer
from scripts.s_data import detector_inputs, references
from scripts.tcp_external import models
from scripts.verify_assets import digest
from scripts.vft_review import compare
from src.change_review import change, pool
from src.pipeline import AAMI_MAP
from src.temporal_fusion import features
from src.research import REPORT, RUN, save


def single_segment(a, fs, parents):
    x, peaks, b = detector_inputs(raw(a, fs))
    rows = compare(a, fs, *parents, detections=(x, peaks, b))
    # Combined F recovery, the final single-lead decision in vft_review.
    base = np.array([6 if t[29] == "REVIEW" else "NSVFX".index(t[29]) for t in rows], int)
    return x, peaks, b, base


def single_record(key, checks, parents):
    for ext in ("hea", "ecg", "dat"):
        fetch(DB, key + "." + ext, checks[ext])
    path = str(ROOT / DB / key)
    h = wfdb.rdheader(path)
    ann = wfdb.rdann(path, "ecg")
    ids = [i for i, s in enumerate(ann.symbol) if s in AAMI_MAP]
    times = ann.sample[ids]
    labels = np.array(["NSVFQ".index(AAMI_MAP[ann.symbol[i]]) for i in ids], int)
    records = []
    missed = np.zeros(4, int)
    for j, (start, end) in enumerate(blocks(h.sig_len, h.fs)):
        a = wfdb.rdrecord(path, sampfrom=int(start), sampto=int(end), channels=[0]).p_signal[:, 0]
        x, peaks, b, base = single_segment(a, h.fs, parents)
        mask = (times >= start) & (times < end)
        y, m = references(peaks, np.rint((times[mask] - start) * 360.0 / h.fs).astype(int), labels[mask])
        missed += m
        records.append(
            dict(b=b.astype("f"), x=x.astype("f"), base=base, y=y, segment=np.full(len(y), j))
        )
    result = {name: np.concatenate([r[name] for r in records]) for name in records[0]}
    cm = events(result["y"], result["base"], missed)
    np.testing.assert_array_equal(cm[:4].sum(1), np.bincount(labels, minlength=5)[:4])
    result["cm"] = cm
    return result


def signals(b, x, models):
    wave = features(b, x)[:, :32]
    return infer(b, x, models), wave, change(wave)


def evaluate(d, bundle):
    b, x, segment, base = [d[k] for k in ("b", "x", "segment", "base")]
    if np.any(np.diff(segment) < 0):
        raise ValueError("Interleaved segments")
    parts = [signals(b[segment == k], x[segment == k], bundle) for k in np.unique(segment)]
    s, w, z = [np.concatenate(col) for col in zip(*parts, strict=True)]
    data = pool(base, s, w, z)
    labels = d["y"][data["ids"]]
    return dict(events=len(base), cm=d["cm"], pool=data, answers=labels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sources", nargs="+", choices=("svdb", "mitdb", "ltdb", "nsrdb_trim", "ltafdb", DB)
    )
    torch.set_num_threads(1)
    with threadpool_limits(1):
        cfg = read("dc-frozen")
        if cfg["parent"] != digest(REPORT / "rs-frozen.json") or cfg["slpdb"] != digest(SOURCE):
            raise ValueError("Changed inputs")
        _, bundle = load()
        for db in parser.parse_args().sources:
            records = {}
            if db == DB:
                parents = models()[0]
                for key, checks in json.loads(SOURCE.read_text()).items():
                    if checks["F"]:
                        records[key] = evaluate(single_record(key, checks, parents), bundle)
                        print(db, key, records[key]["cm"][3], flush=True)
            else:
                for key, parent in read("rs-" + db)["records"].items():
                    with np.load(RUN / "mt" / db / (key + ".npz")) as d:
                        np.testing.assert_array_equal(d["cm"], parent["cm"])
                        records[key] = evaluate(d, bundle)
                    print(db, key, records[key]["events"], flush=True)
            save(
                REPORT / f"dc-{db}.json", dict(frozen=digest(REPORT / "dc-frozen.json"), records=records)
            )
