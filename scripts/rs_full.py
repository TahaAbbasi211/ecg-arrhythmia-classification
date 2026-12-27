"""Full NSRDB F-positive records, one review budget per record, hourly preprocessing."""

import argparse
import numpy as np
from threadpoolctl import threadpool_limits
import torch
import wfdb
from scripts.mlf_data import ROOT, fetch, manifest
from scripts.mlf_freeze import events
from scripts.mlf_prepare import raw
from scripts.r_signals import blocks
from scripts.rs_nsr import DB, KEYS
from scripts.rs_fetch import DIRECTORY
from scripts.s_data import detector_inputs, references
from scripts.tcp_external import models
from scripts.vft_review import compare
from src.pipeline import AAMI_MAP
from src.research import RUN


def segment(a, b, fs, bundle):
    parents, dual, group, *_ = bundle
    x, peaks, w = detector_inputs(raw(a, fs))
    rows = compare(a, fs, *parents, (b, dual), group, metric_review=True, detections=(x, peaks, w))
    labels = np.array([6 if t[-1] == "REVIEW" else "NSVFX".index(t[-1]) for t in rows], int)
    return dict(x=x.astype("f"), b=w.astype("f"), base=labels), peaks


def prepare(key, bundle, trim=False):
    hashes = manifest(DB)
    for ext in ("hea", "atr", "dat"):
        name = f"{key}.{ext}"
        fetch(DB, name, hashes[name])
    path = str(ROOT / DB / key)
    h = wfdb.rdheader(path)
    ann = wfdb.rdann(path, "atr")
    ids = [i for i, s in enumerate(ann.symbol) if s in AAMI_MAP]
    times = ann.sample[ids]
    labels = np.array(["NSVFQ".index(AAMI_MAP[ann.symbol[i]]) for i in ids], int)
    rows = []
    missed = np.zeros(4, int)
    for j, (start, end) in enumerate(blocks(h.sig_len, h.fs)):
        if trim:
            end = min(end, int(ann.sample[-1]) + 1)
            if start >= end:
                break
        # Gain is unspecified. Match the fixed digital scaling in the LTDB experiment.
        record = wfdb.rdrecord(path, sampfrom=int(start), sampto=int(end), physical=False)
        a, b = record.d_signal.T.astype(float) / 200
        row, peaks = segment(a, b, h.fs, bundle)
        use = (times >= start) & ((times < end) | ((end == h.sig_len) & (times == end)))
        y, m = references(peaks, np.rint((times[use] - start) * 360.0 / h.fs).astype(int), labels[use])
        missed += m
        rows.append(dict(row, y=y, segment=np.full(len(y), j)))
        print(key, j, len(y), flush=True)
    data = {name: np.concatenate([r[name] for r in rows]) for name in rows[0]}
    cm = events(data["y"], data["base"], missed)
    np.testing.assert_array_equal(cm[:4].sum(1), np.bincount(labels, minlength=5)[:4])
    directory = RUN / "mt" / ("nsrdb_trim" if trim else DB)
    directory.mkdir(exist_ok=True, parents=True)
    np.savez(directory / (key + ".npz"), **data, cm=cm)
    print(key, cm[3].tolist(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("keys", nargs="+", choices=KEYS)
    parser.add_argument(
        "--trim",
        action="store_true",
        help="Stop just after the last annotation for sensitivity analysis",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(1):
        bundle = models()
        # Verify the fast research detector and comparator against a portable control.
        a, b = wfdb.rdrecord(str(DIRECTORY / "204"), sampto=1800 * 128).p_signal.T
        row, _ = segment(a, b, 128, bundle)
        with np.load(RUN / "mt" / "ltafdb" / "204.npz") as parent:
            np.testing.assert_array_equal(row["base"], parent["base"])
        for key in args.keys:
            prepare(key, bundle, args.trim)
