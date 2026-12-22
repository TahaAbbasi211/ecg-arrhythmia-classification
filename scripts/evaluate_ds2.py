"""End-to-end evaluation of the inference pipeline on the 22 DS2 test patients.

Uses strict 1-to-1 ANSI/AAMI EC57 greedy nearest matching within 0.1 s (`36` samples),
prints the 4x4 confusion matrix, AAMI VEB/SVEB Sensitivity & Positive Predictivity,
and the breakdown with vs without sustained-atrial-rhythm record 232.

Usage:
    python scripts/evaluate_ds2.py                    # portable v3.2 detector + v3.1 HGB
    python scripts/evaluate_ds2.py --scipy            # scipy + wfdb XQRS reference
    python scripts/evaluate_ds2.py --json out.json    # also write machine-readable results
"""

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from sklearn.metrics import (  # noqa: E402
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from src.pipeline import AAMI_MAP, CLASSES, analyze, analyze_portable, load_model  # noqa: E402

DATA_DIR = os.path.join(ROOT, "data", "mitdb")
DS2 = [
    100,
    103,
    105,
    111,
    113,
    117,
    121,
    123,
    200,
    202,
    210,
    212,
    213,
    214,
    219,
    221,
    222,
    228,
    231,
    232,
    233,
    234,
]


def match_peaks_1to1(a_samples, det_peaks, tolerance=36):
    """Strict 1-to-1 greedy nearest matching between sorted annotations and detected peaks."""
    a_arr = np.asarray(a_samples, dtype=np.int64)
    p_arr = np.asarray(det_peaks, dtype=np.int64)
    if a_arr.size == 0 or p_arr.size == 0:
        return []

    candidates = []
    for i, p in enumerate(p_arr):
        lo = int(np.searchsorted(a_arr, p - tolerance, side="left"))
        hi = int(np.searchsorted(a_arr, p + tolerance, side="right"))
        for j in range(lo, hi):
            candidates.append((abs(int(a_arr[j]) - int(p)), i, j))

    candidates.sort()
    used_det = set()
    used_ann = set()
    matches = []
    for _, i, j in candidates:
        if i in used_det or j in used_ann:
            continue
        used_det.add(i)
        used_ann.add(j)
        matches.append((i, j))

    matches.sort(key=lambda pair: pair[0])
    return matches


def summarize_classification(y_true, y_pred):
    """Compute per-class metrics, NSV macro F1, accuracy, EC57 VEB/SVEB stats, and 4x4 CM."""
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2, 3], zero_division=0
    )
    macro = float(f1_score(y_true, y_pred, labels=[0, 1, 2], average="macro", zero_division=0))
    acc = float(np.mean(np.asarray(y_true) == np.asarray(y_pred))) if y_true else 0.0
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3]).tolist()
    return {
        "beats": int(len(y_true)),
        "accuracy": acc,
        "macro_f1": macro,
        "per_class": {
            CLASSES[c]: {
                "precision": float(precision[c]),
                "recall": float(recall[c]),
                "f1": float(f1[c]),
                "support": int(support[c]),
            }
            for c in range(4)
        },
        "aami_ec57": {
            "VEB_sensitivity": float(recall[2]),
            "VEB_ppv": float(precision[2]),
            "SVEB_sensitivity": float(recall[1]),
            "SVEB_ppv": float(precision[1]),
        },
        "confusion_matrix": cm,
    }


def evaluate(fn, bundle, records=DS2, tolerance=36):
    """Run `fn` on every record and compare 1-to-1 with expert annotations."""
    import wfdb

    y_true, y_pred, offsets, rec_tags = [], [], [], []
    n_ann = n_det = n_tp = 0
    per_record = {}

    for rec in records:
        record = wfdb.rdrecord(os.path.join(DATA_DIR, str(rec)))
        ann = wfdb.rdann(os.path.join(DATA_DIR, str(rec)), "atr")
        ch = record.sig_name.index("MLII")
        t0 = time.time()
        res = fn(record.p_signal[:, ch], record.fs, bundle)
        elapsed = time.time() - t0

        keep = [i for i, s in enumerate(ann.symbol) if s in AAMI_MAP]
        a_samples = ann.sample[keep]
        a_labels = [AAMI_MAP[ann.symbol[i]] for i in keep]

        n_ann += len(a_samples)
        n_det += len(res["peaks"])

        matches = match_peaks_1to1(a_samples, res["peaks"], tolerance=tolerance)
        n_tp += len(matches)
        for i, j in matches:
            p = int(res["peaks"][i])
            c = int(res["pred"][i])
            offsets.append(int(a_samples[j]) - p)
            if a_labels[j] in CLASSES:
                y_true.append(CLASSES.index(a_labels[j]))
                y_pred.append(c)
                rec_tags.append(int(rec))

        per_record[int(rec)] = {
            "annotated": int(len(a_samples)),
            "detected": int(len(res["peaks"])),
            "matched": int(len(matches)),
            "seconds": round(elapsed, 2),
        }

    summary = summarize_classification(y_true, y_pred)
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)
    rec_arr = np.asarray(rec_tags, dtype=np.int64)
    excl_mask = rec_arr != 232
    excl_summary = summarize_classification(
        y_true_arr[excl_mask].tolist(),
        y_pred_arr[excl_mask].tolist(),
    )

    return {
        "annotated": n_ann,
        "detected": n_det,
        "matched": n_tp,
        "sensitivity": n_tp / n_ann if n_ann else 0.0,
        "positive_predictivity": n_tp / n_det if n_det else 0.0,
        "offset_percentiles_5_50_95": (
            [float(v) for v in np.percentile(offsets, [5, 50, 95])] if offsets else [0.0, 0.0, 0.0]
        ),
        **summary,
        "excl_rec_232": excl_summary,
        "per_record": per_record,
        "y_true": y_true,
        "y_pred": y_pred,
    }


def report(result, name):
    print("=" * 24, name)
    print(
        "annotated:",
        result["annotated"],
        "| detected:",
        result["detected"],
        "| matched (1:1):",
        result["matched"],
    )
    print(
        "detector sensitivity:",
        round(result["sensitivity"], 4),
        "| positive predictivity:",
        round(result["positive_predictivity"], 4),
    )
    print("offset percentiles 5/50/95:", result["offset_percentiles_5_50_95"])
    print(
        classification_report(
            result["y_true"],
            result["y_pred"],
            labels=[0, 1, 2, 3],
            target_names=CLASSES,
            digits=3,
            zero_division=0,
        )
    )
    print("confusion matrix (rows=true N,S,V,F | cols=pred N,S,V,F):")
    for lbl, row in zip(CLASSES, result["confusion_matrix"]):
        print(f"  {lbl}: {row}")
    ec = result["aami_ec57"]
    print(
        f"AAMI EC57: VEB Sens={ec['VEB_sensitivity']:.3f} P+={ec['VEB_ppv']:.3f} | "
        f"SVEB Sens={ec['SVEB_sensitivity']:.3f} P+={ec['SVEB_ppv']:.3f}"
    )
    print("macro F1 (N,S,V):", round(result["macro_f1"], 3), "| accuracy:", round(result["accuracy"], 4))
    ex = result["excl_rec_232"]
    print(
        f"excl. record 232 ({ex['beats']} beats): "
        f"S F1={ex['per_class']['S']['f1']:.3f} "
        f"(P={ex['per_class']['S']['precision']:.3f}, R={ex['per_class']['S']['recall']:.3f}) | "
        f"Macro F1={ex['macro_f1']:.3f} | Acc={ex['accuracy']:.4f}"
    )
    slowest = sorted(result["per_record"].items(), key=lambda kv: -kv[1]["seconds"])[:3]
    print("slowest records:", [(r, v["seconds"]) for r, v in slowest])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--scipy",
        action="store_true",
        help="evaluate the scipy + wfdb XQRS reference instead of the portable pipeline",
    )
    ap.add_argument(
        "--model",
        default=None,
        help="path to model JSON or joblib bundle (defaults to export/ecg_model_v3.json)",
    )
    ap.add_argument("--json", help="write the results to this JSON file")
    ap.add_argument("--records", nargs="*", type=int, default=DS2)
    args = ap.parse_args()

    bundle = load_model(args.model)
    fn = analyze if args.scipy else analyze_portable
    name = "scipy + XQRS reference" if args.scipy else "portable pipeline (v3.2 Pan-Tompkins + v3.1 HGB)"
    result = evaluate(fn, bundle, args.records)
    report(result, name)

    if args.json:
        payload = {k: v for k, v in result.items() if k not in ("y_true", "y_pred")}
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=1)
        print("wrote", args.json)


if __name__ == "__main__":
    main()
