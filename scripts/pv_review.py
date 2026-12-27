"""Audit the frozen dual-lead peak validator on an offline two-column recording."""

import argparse
import csv
from pathlib import Path
import numpy as np
from scripts.dro_report import read
from scripts.pv_freeze import protocol
from scripts.train_v3 import fast_filtfilt_sos
from scripts.verify_assets import digest
from src.peak_burst import sustained
from src.peak_risk import veto
from src.peak_validation import NAMES, extract, masks
from src.research import REPORT


QRS_FIELDS = [
    "qrs_anchors",
    "delay_360hz",
    "lag_error_360hz",
    "template_primary",
    "template_secondary",
    "paired_shape",
    "noise_score",
    "qrs_keep",
    "qrs_decision",
]


def template_audit(signal, fs, peaks, base, x):
    from scripts.qv_freeze import protocol as template_protocol
    from src.qrs_validation import COLUMNS as fields, features, evidence
    from src.qrs_protection import revised

    cfg = read("qv-frozen")
    report = read("qv-summary")
    if (
        cfg["protocol"] != template_protocol()
        or report["frozen"] != digest(REPORT / "qv-frozen.json")
        or report["followup"]["rule"] != digest(Path("src/qrs_protection.py"))
    ):
        raise ValueError("Changed QRS validation rule")
    q = features(signal, fs, peaks, base, x, fast_filtfilt_sos)
    e = evidence(peaks, base, x, q, read("pv-risk")["model"])
    mask = e["baseline"] | revised(e, q, cfg["best"]["rule"])
    columns = [
        fields.index(k)
        for k in ("anchors", "delay", "residual", "template_a", "template_b", "paired_shape")
    ]
    result = []
    for i, removed in enumerate(mask):
        values = q[i, columns].tolist() if q[i, 0] else [""] * len(columns)
        result.append(
            [
                *values,
                e["risk"][i] if e["eligible"][i] else "",
                int(not removed),
                "EXCLUDED" if removed else LABELS[base[i]],
            ]
        )
    return result


LABELS = ("N", "S", "V", "F", "X", "MISSED", "REVIEW")


def audit(signal, fs, bundle, exploratory=False, qrs=False):
    from scripts.rs_full import segment

    if read("pv-frozen")["protocol"] != protocol():
        raise ValueError("Changed peak validation protocol")
    peaks, x = extract(signal, fs, fast_filtfilt_sos)
    data, original = segment(*signal.T, fs, bundle)
    np.testing.assert_array_equal(peaks, original)
    base = data["base"]
    removed = masks(base, x)["adaptive"]
    extra = np.zeros(len(base), bool)
    if exploratory:
        if digest(REPORT / "pv-risk.json") != read("pv-summary")["risk"]:
            raise ValueError("Changed supplemental noise classifier")
        extra = sustained(peaks, veto(base, x, read("pv-risk")["model"]) & ~removed)
    extra_fields = template_audit(signal, fs, peaks, base, x) if qrs else [()] * len(peaks)
    for p, label, rejected, features, flag, details in zip(
        peaks, base, removed, x, extra, extra_fields, strict=True
    ):
        yield (
            int(p),
            LABELS[label],
            int(not rejected),
            "EXCLUDED" if rejected else LABELS[label],
            *[float(features[NAMES.index(k)]) for k in COLUMNS],
            *([int(flag)] if exploratory else []),
            *details,
        )


COLUMNS = ("lag", "agreement", "a_quality", "b_quality", "a_square", "b_square")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--leads", nargs=2, required=True)
    parser.add_argument("--fs", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--burst-audit",
        action="store_true",
        help="Flag additional exploratory exclusions without changing the primary decision",
    )
    parser.add_argument(
        "--qrs-audit",
        action="store_true",
        help="Append morphology and timing evidence and the protected QRS decision",
    )
    args = parser.parse_args()
    with args.input.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if len(set(args.leads)) != 2 or any((reader.fieldnames or []).count(k) != 1 for k in args.leads):
            parser.error("Provide two distinct ECG columns")
        signal = np.asarray([[float(r[k]) for k in args.leads] for r in reader], float)
    from scripts.tcp_external import models

    rows = list(audit(signal, args.fs, models(), args.burst_audit, args.qrs_audit))
    with args.output.open("x", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["peak_360hz", "original", "keep", "validated", *COLUMNS]
            + (["burst_flag"] if args.burst_audit else [])
            + (QRS_FIELDS if args.qrs_audit else [])
        )
        writer.writerows(rows)
    print(len(rows), "detections,", sum(r[2] == 0 for r in rows), "excluded. Research only.")
    if args.qrs_audit:
        print(sum(r[-2] == 0 for r in rows), "total exclusions with QRS validation.")


if __name__ == "__main__":
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(1)
    with threadpool_limits(1):
        main()
