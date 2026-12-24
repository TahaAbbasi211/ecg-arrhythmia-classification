"""Compare frozen post-detection policies on every test record with paired matching."""

import argparse
from collections import Counter
import json
from pathlib import Path
import time
import numpy as np
from threadpoolctl import threadpool_limits
import wfdb
from scripts.evaluate import protocols
from scripts.p_external import patient_map
from scripts.r_inference import decisions, load
from scripts.r_signals import blocks
from scripts.s_data import references, UNMATCHED
from scripts.s_select import counts, summary
from scripts.verify_assets import verify
from src import pipeline
from src.datasets import spec, acquire
from src.research import CFG, REPORT, RUN, save


def score_block(a, labels, peaks, index, paths):
    """Match raw and classified sets separately. Re-match ties when a candidate is removed."""
    raw, _ = references(peaks, a, labels)
    y, missed = references(peaks[index], a, labels)
    # A reference cannot be eligible for two peaks if their distance exceeds twice the tolerance.
    near = np.diff(peaks) <= 2 * CFG["tolerance"]
    shared = np.r_[False, near] | np.r_[near, False]
    output = {}
    for name, (pred, remove) in paths.items():
        keep = ~remove
        raw_keep = np.ones(len(peaks), bool)
        raw_keep[index[remove]] = False
        if shared[index[remove]].any():
            current, _ = references(peaks[raw_keep], a, labels)
            kept, omitted = references(peaks[index[keep]], a, labels)
        else:
            current = raw[raw_keep]
            kept = y[keep]
            omitted = missed + np.bincount(y[remove], minlength=6)[:4]
        matches = int((current != UNMATCHED).sum())
        det = np.array([matches, len(current) - matches, len(a) - matches])
        cms = counts(kept, pred[keep], omitted)
        output[name] = dict(**cms, detector=det, removed=np.bincount(y[remove], minlength=6))
    return output


def accumulate(dest, src):
    for name, results in src.items():
        if name not in dest:
            dest[name] = {k: v.copy() for k, v in results.items()}
        else:
            for k, v in results.items():
                dest[name][k] += v


def pooled(values):
    cms = {k: values[k] for k in ("matched", "full")}
    tp, fp, fn = map(int, values["detector"])
    return dict(
        **summary(cms),
        detector=dict(tp=tp, fp=fp, fn=fn, precision=tp / (tp + fp), recall=tp / (tp + fn)),
        removed=values["removed"],
    )


def failures(before, after):
    failed = []
    if after["detector"]["fp"] >= before["detector"]["fp"]:
        failed.append("detector.fp")
    if after["detector"]["fn"] > before["detector"]["fn"]:
        failed.append("detector.fn")
    for mode in ("full", "matched"):
        keys = [label + "_" + metric for label in "NV" for metric in ("precision", "recall", "f1")]
        if mode == "full":
            keys += ["S_precision", "S_recall", "S_f1"]
        for key in keys:
            a, b = before[mode][key], after[mode][key]
            if a is None or b is None or b < a or (key == "S_precision" and b == a):
                failed.append(mode + "." + key)
    return failed


def check_baseline(db, totals):
    # Guard against workflow drift on previously examined data.
    if db == "ltdb":
        return
    if db == "edb":
        old = json.loads((REPORT / "p-edb.json").read_text())
        for mode in ("matched", "full"):
            np.testing.assert_array_equal(totals["base-none"][mode], old[mode]["reference"]["cm"])
        return
    tag = {"mitdb": "B", "svdb": "D"}[db]
    old = json.loads((REPORT / f"{tag}.json").read_text())
    for mode in ("matched", "full"):
        np.testing.assert_array_equal(totals["base-none"][mode], old[mode]["cm"])
    tp, fp, fn = totals["base-none"]["detector"]
    det = old["detection"]
    np.testing.assert_array_equal([tp, tp + fp, tp + fn], [det["matches"], det["det"], det["ann"]])


def evaluate(db, wait):
    verify()
    freeze, models = load()
    cfg = spec(db)
    acquire(db, offline=True)
    records = protocols() if db == "mitdb" else cfg["records"]
    mapping = patient_map(records) if db == "edb" else {k: k for k in records}
    fresh = db == "ltdb"
    cache = Path((RUN / ("r-cache.txt" if fresh else "r-replay.txt")).read_text(encoding="utf-8"))
    ready = cache / ("complete" if fresh else db)
    end_time = time.monotonic() + wait
    while not ready.exists() and time.monotonic() < end_time:
        time.sleep(2)
    if not ready.exists():
        raise ValueError(f"Signal cache incomplete for {db}")
    groups = {}
    symbols = Counter()
    seconds = 0
    nblocks = 0
    for key in records:
        path = str(Path(cfg["path"]) / key)
        header = wfdb.rdheader(path)
        ann = wfdb.rdann(path, "atr")
        symbols.update(ann.symbol)
        seconds += header.sig_len / header.fs
        idx = [i for i, s in enumerate(ann.symbol) if s in pipeline.AAMI_MAP]
        times = ann.sample[idx]
        labels = np.array(["NSVFQ".index(pipeline.AAMI_MAP[ann.symbol[i]]) for i in idx], int)
        intervals = blocks(header.sig_len, header.fs) if fresh else [(0, header.sig_len)]
        accounted = 0
        for i, (start, end) in enumerate(intervals):
            filename = f"{key}-{i}.npz" if fresh else f"{db}-{key}.npz"
            with np.load(cache / filename, allow_pickle=False) as data:
                if int(data["start"]) != start or int(data["end"]) != end:
                    raise ValueError("Block mismatch")
                values = dict(data)
            # Retain an annotation at the exclusive end of SVDB 860 in the final denominator.
            use = (times >= start) & ((times < end) | ((times == end) & (end == header.sig_len)))
            accounted += use.sum()
            a = np.rint((times[use] - start) * 360.0 / header.fs).astype(int)
            pred = decisions(values, freeze, models)
            rows = score_block(a, labels[use], values["peaks"], values["index"], pred)
            accumulate(groups.setdefault(mapping[key], {}), rows)
            nblocks += 1
        if accounted != len(labels):
            raise ValueError("Incomplete reference accounting")
        print(db, key, flush=True)
    totals = {}
    for unit in groups.values():
        accumulate(totals, unit)
    check_baseline(db, totals)
    scores = {name: pooled(row) for name, row in totals.items()}
    for name, row in scores.items():
        if name.endswith("-none"):
            continue
        row["failed_vs_production"] = failures(scores["base-none"], row)
        row["failed_vs_parent"] = failures(scores[name.split("-")[0] + "-none"], row)
        print(name, row["detector"], row["full"]["S_precision"], row["failed_vs_production"], flush=True)
    result = dict(
        db=db,
        records=len(records),
        units=len(groups),
        unit="record" if db in ("ltdb", "svdb") else "patient",
        blocks=nblocks,
        hours=seconds / 3600,
        symbols=dict(symbols),
        scores=scores,
        by_unit=groups,
        freeze=freeze,
    )
    save(REPORT / f"r-{db}.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sources", nargs="+", choices=["ltdb", "mitdb", "svdb", "edb"])
    parser.add_argument("--wait", type=int, default=0)
    args = parser.parse_args()
    with threadpool_limits(2):
        for db in args.sources:
            evaluate(db, args.wait)
