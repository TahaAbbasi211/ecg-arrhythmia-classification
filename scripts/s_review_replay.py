"""Reproduce the two NPR target records or audit the full prior 40. Never update their labels."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

from scripts import cld_cache, cld_review, npr_cache, npr_review
from scripts.avd_report import REF
from scripts.ibv_followup import download, waveform
from scripts.npr_reserve import independent
from scripts.rsn_metrics import measure
from scripts.s_review_report import RESULT, bundle, npr_targets, flagged
from scripts.verify_assets import digest
from src.cld import policy
from src.npr_features import atrial
from src.research import REPORT, RUN
from src.s_review import FIELDS, features, shadow


def cached(k, record):
    # Reconstruct each stage from its own frozen inputs, without running the deep stack.
    with np.load(RUN / f"cld-{k}.npz") as f:
        if f["stamp"].item() != cld_cache.stamp(record):
            raise ValueError("Stale CLD cache")
        p, pred = f["p"], f["pred"]
        (_, out), info, data = policy(
            (p, pred), p[pred == 1], f["x"], f["ok"], k, cld_review.read("cld-frozen")
        )
    d = npr_cache.read(k)
    final, _ = npr_review.verify((d["p"], d["q"]), d["peaks"], d["x"], d["d"], k)
    return (p, pred, out, info, data), final, d["t"], d["y"]


def fresh(k, record, signal, fs):
    import wfdb
    from scripts.cpa_data import ROOT

    person = "icentia-" + k
    first = cld_review.infer(signal, fs, person)
    _, final, _, _ = npr_review.infer(signal, fs, person)
    ann = wfdb.rdann(str(ROOT / record["segment"]), "atr")
    keep = np.flatnonzero(np.asarray(ann.symbol) != "+")
    t = np.rint(ann.sample[keep] * 360 / fs).astype(int)
    y = np.array(["NSVFQ".index(ann.symbol[i]) for i in keep], int)
    return first, final, t, y


def assess(first, final, model, limit):
    p, before, out, info, c = first
    keep = ~info["active"]
    peaks = p[out == 1]
    np.testing.assert_array_equal(peaks, p[before == 1][keep])
    x = features(peaks, np.column_stack([c["cycle"], c["share"], c["distance"], c["penalty"]])[keep])
    scores, strict, queue = flagged(x, model, limit)
    # Intersect with NPR. Never transfer evidence by row number across expanded grids.
    _, q = final
    masks = [shadow(final, peaks, f)[1] != q for f in (strict, queue)]
    return dict(zip(peaks, zip(scores, x, strict=True), strict=True)), masks


def audit(k, inputs, model, limit, expected, raw=None):
    first, final, t, y = inputs
    evidence, masks = assess(first, final, model, limit)
    p, q = final
    idx = np.flatnonzero(q == 1)
    refs = []
    for tol, ms in ((36, 100), (54, 150)):
        cm = measure(p, t, y, tol, q)["cm"]
        for j, label in enumerate("NSVF"):
            got = (cm[j].sum(), cm[j, j], cm[:, j].sum() - cm[j, j])
            np.testing.assert_equal(got, expected[k, ms, label], err_msg=f"{k} {ms} {label}")
        refs.append(npr_cache.reference(p, t, y, tol))
    rr = np.diff(p) / 360
    wave = atrial(*raw, p[idx]) if raw is not None and len(idx) else None
    for i, j in enumerate(idx):
        score, x = evidence.get(p[j], ("", [""] * len(FIELDS)))
        before = rr[max(0, j - 3) : j].tolist()
        after = rr[j : j + 3].tolist()
        proxy = [a[i] for a in wave[1:]] if wave is not None else [""] * 3
        yield [
            k,
            p[j],
            *(REF[r[j]] for r in refs),
            score,
            *(int(m[j]) for m in masks),
            *([""] * (3 - len(before)) + before),
            *(after + [""] * (3 - len(after))),
            *proxy,
            *x,
        ]


def run(output, all_records=False, raw=False):
    model = bundle()
    report = json.loads(RESULT.read_text())
    if any(digest(Path(p)) != h for p, h in report["sources"].items()):
        raise ValueError("Stale review cutoff")
    records = independent()
    if set(records).intersection(model["fit"] + model["calibration"]):
        raise ValueError("Unexpected overlap")
    with (REPORT / "npr-patients.csv").open() as stream:
        expected = {
            (r["patient"], int(r["tolerance_ms"]), r["class"]): tuple(
                int(r[key]) for key in ("references", "tp", "fp")
            )
            for r in csv.DictReader(stream)
            if r["sample"] == "held" and r["arm"] == "verified"
        }
    keys = sorted(records) if all_records else npr_targets()["100"]["targets"]
    rows = []
    for k in keys:
        record = records[k]
        lead = None
        if raw:
            download((k, record))
            lead = waveform(record)
            inputs = fresh(k, record, *lead)
        else:
            inputs = cached(k, record)
        rows.extend(audit(k, inputs, model, report["queue_limit"], expected, lead))
    with output.open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "patient",
                "peak_360hz",
                "ref100",
                "ref150",
                "score",
                "strict",
                "queue",
                "rr_minus3",
                "rr_minus2",
                "rr_minus1",
                "rr_plus1",
                "rr_plus2",
                "rr_plus3",
                "pre_qrs_amp",
                "pre_qrs_ms",
                "pre_qrs_noise",
                *FIELDS,
            ]
        )
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Include all 40 historical NPR patients")
    parser.add_argument(
        "--raw",
        action="store_true",
        help="Download verified leads and replay frozen deep models instead of caches",
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        with threadpool_limits(1):
            run(args.output, args.all, args.raw)
    except FileNotFoundError as e:
        parser.error(f"Missing {e.filename}. See docs/research/s_review.md for replay prerequisites.")
