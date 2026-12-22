"""Full PhysioNet SVDB external evaluation + consolidated v3.2 benchmark runner.

Evaluates the frozen v3.1 HGB model and v3.2 Pan-Tompkins detector across:
  1. PhysioNet SVDB (all 78 records, 128 -> 360 Hz, zero retraining):
     - Annotation-aligned (78 records + first-15 subset for comparison with v3.0)
     - Matched-beat from raw signal using v3.2 Pan-Tompkins + custom 1-to-1 matching
  2. MIT-BIH DS2 matched-beat (22 records including 202, custom 1-to-1 matching + excl. 232)
  3. Resilience checks on app/samples/record_200.csv (0.2x mid-recording drop + 1e7x ADC scale)

Usage:
    D:\\ANACONDA\\python.exe scripts/evaluate_svdb.py --json docs/v3.2_benchmark_results.json
    D:\\ANACONDA\\python.exe scripts/evaluate_svdb.py --skip-download --limit 15
"""

import argparse
import json
import os
import sys
import time
import urllib.request

import numpy as np
from scipy.signal import sosfilt as scipy_sosfilt
import wfdb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.signal_io import read_signal_frame  # noqa: E402
from scripts.evaluate_ds2 import (  # noqa: E402
    DS2,
    evaluate as evaluate_ds2,
    match_peaks_1to1,
    summarize_classification,
)
from src import features_v3, portable  # noqa: E402
from src.pipeline import AAMI_MAP, CLASSES, analyze_portable, load_model  # noqa: E402

SVDB_DIR = os.path.join(ROOT, "data", "svdb")
SVDB_FIRST15 = {
    "800",
    "801",
    "802",
    "803",
    "804",
    "805",
    "806",
    "807",
    "808",
    "809",
    "810",
    "811",
    "812",
    "820",
    "821",
}
FS = 360
PRE, POST = 90, 110


def fast_filtfilt_sos(sos, x, padlen=720):
    """Scipy-accelerated SOS filtfilt equivalent to `portable.filtfilt`."""
    arr = np.asarray(x, dtype=float)
    if arr.size == 0:
        return np.array([], dtype=float)
    n = min(padlen, len(arr) - 1)
    left = 2.0 * arr[0] - arr[n:0:-1]
    right = 2.0 * arr[-1] - arr[-2 : -(n + 2) : -1]
    y = np.concatenate([left, arr, right])
    y = scipy_sosfilt(sos, y)
    y = scipy_sosfilt(sos, y[::-1])[::-1]
    return y[n : len(y) - n]


def fetch_svdb_record_list():
    """Fetch the official 78-record SVDB list, falling back to local headers if offline."""
    try:
        req = urllib.request.Request(
            "https://physionet.org/files/svdb/1.0.0/RECORDS",
            headers={"User-Agent": "ecg-v32-benchmark/1.0"},
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            names = [line.strip() for line in resp.read().decode("utf-8").splitlines() if line.strip()]
            if names:
                return names
    except Exception as exc:
        print(f"Warning: could not fetch PhysioNet SVDB RECORDS ({exc}); checking local {SVDB_DIR}")

    if not os.path.isdir(SVDB_DIR):
        raise RuntimeError("SVDB RECORDS unreachable and local data/svdb directory does not exist.")
    local = sorted(os.path.splitext(f)[0] for f in os.listdir(SVDB_DIR) if f.endswith(".hea"))
    if not local:
        raise RuntimeError("No local SVDB records found in data/svdb.")
    return local


def ensure_svdb_downloaded(records, skip_download=False):
    """Download missing SVDB records into data/svdb with bounded per-batch retries."""
    os.makedirs(SVDB_DIR, exist_ok=True)
    missing = [
        r
        for r in records
        if not (
            os.path.exists(os.path.join(SVDB_DIR, f"{r}.hea"))
            and os.path.exists(os.path.join(SVDB_DIR, f"{r}.dat"))
            and os.path.exists(os.path.join(SVDB_DIR, f"{r}.atr"))
        )
    ]
    if not missing:
        return
    if skip_download:
        raise RuntimeError(
            f"{len(missing)} SVDB records missing locally and --skip-download set: {missing[:5]}"
        )

    print(f"Downloading {len(missing)} missing SVDB records into {SVDB_DIR}...")
    for attempt in range(1, 4):
        still_missing = [
            r
            for r in missing
            if not (
                os.path.exists(os.path.join(SVDB_DIR, f"{r}.hea"))
                and os.path.exists(os.path.join(SVDB_DIR, f"{r}.dat"))
                and os.path.exists(os.path.join(SVDB_DIR, f"{r}.atr"))
            )
        ]
        if not still_missing:
            return
        try:
            wfdb.dl_database(
                "svdb",
                dl_dir=SVDB_DIR,
                records=still_missing,
                keep_subdirs=False,
                overwrite=False,
            )
        except Exception as exc:
            print(f"  Download attempt {attempt} encountered error: {exc}")
            if attempt == 3:
                raise
            time.sleep(2)


def evaluate_svdb(records, bundle):
    """Run both annotation-aligned and matched-beat evaluations over SVDB records."""
    with open(os.path.join(ROOT, "export", "ecg_config.json"), encoding="utf-8") as fh:
        cfg = json.load(fh)
    sos_main = np.asarray(cfg["sos_main"], dtype=float)
    sos_det = np.asarray(cfg["sos_det"], dtype=float)
    model = bundle["model"]
    weights = np.asarray(bundle["decision_weights"], dtype=np.float64)

    aligned_true, aligned_pred, aligned_recs = [], [], []
    e2e_true, e2e_pred, e2e_recs, e2e_offsets = [], [], [], []
    n_ann_total = n_det_total = n_tp_total = 0
    loaded_records = []

    for idx, rec_id in enumerate(records, 1):
        rec = wfdb.rdrecord(os.path.join(SVDB_DIR, rec_id))
        ann = wfdb.rdann(os.path.join(SVDB_DIR, rec_id), "atr")
        loaded_records.append(rec_id)

        raw = rec.p_signal[:, 0]
        sig_clean = portable.sanitize_signal(raw, rec.fs)
        sig_360 = portable.to_360hz(sig_clean, rec.fs)
        sig_f = fast_filtfilt_sos(sos_main, sig_360)
        ratio = FS / float(rec.fs)

        keep = [i for i, sym in enumerate(ann.symbol) if sym in AAMI_MAP]
        a_samples = np.round(ann.sample[keep] * ratio).astype(int)
        a_labels = [AAMI_MAP[ann.symbol[i]] for i in keep]

        # 1) Annotation-aligned evaluation (all non-Q beats with full 200-sample window)
        x_al, y_al, rr_al = [], [], []
        for k in range(1, len(a_samples) - 1):
            p = int(a_samples[k])
            if p - PRE < 0 or p + POST > len(sig_f) or a_labels[k] == "Q":
                continue
            x_al.append(sig_f[p - PRE : p + POST])
            y_al.append(CLASSES.index(a_labels[k]))
            rr_al.append([int(a_samples[k] - a_samples[k - 1]), int(a_samples[k + 1] - a_samples[k])])

        if x_al:
            f_al = features_v3.extract_recording_features_v3(x_al, rr_al, fs=FS)
            p_al = np.asarray([portable.hgb_predict_proba(model, row) for row in f_al], dtype=np.float64)
            pred_al = (p_al * weights).argmax(1)
            aligned_true.extend(y_al)
            aligned_pred.extend(pred_al.tolist())
            aligned_recs.extend([rec_id] * len(y_al))

        # 2) Matched-beat evaluation from raw signal (v3.2 Pan-Tompkins + strict 1:1 matching)
        det_peaks = portable.detect_rpeaks(sig_f, sos_det, fs=FS)
        x_e2e, rr_e2e, used_e2e = [], [], []
        for k in range(1, len(det_peaks) - 1):
            p = int(det_peaks[k])
            if p - PRE < 0 or p + POST > len(sig_f):
                continue
            x_e2e.append(sig_f[p - PRE : p + POST])
            rr_e2e.append([int(det_peaks[k] - det_peaks[k - 1]), int(det_peaks[k + 1] - det_peaks[k])])
            used_e2e.append(p)

        n_ann_total += len(a_samples)
        n_det_total += len(used_e2e)
        if x_e2e:
            f_e2e = features_v3.extract_recording_features_v3(x_e2e, rr_e2e, fs=FS)
            p_e2e = np.asarray(
                [portable.hgb_predict_proba(model, row) for row in f_e2e], dtype=np.float64
            )
            pred_e2e = (p_e2e * weights).argmax(1)

            matches = match_peaks_1to1(a_samples, used_e2e, tolerance=36)
            n_tp_total += len(matches)
            for i_det, j_ann in matches:
                e2e_offsets.append(int(a_samples[j_ann]) - int(used_e2e[i_det]))
                if a_labels[j_ann] in CLASSES:
                    e2e_true.append(CLASSES.index(a_labels[j_ann]))
                    e2e_pred.append(int(pred_e2e[i_det]))
                    e2e_recs.append(rec_id)

        if idx % 15 == 0 or idx == len(records):
            print(f"  SVDB progress: {idx}/{len(records)} records processed")

    al_summary = summarize_classification(aligned_true, aligned_pred)
    e2e_summary = summarize_classification(e2e_true, e2e_pred)

    al_15_mask = [r in SVDB_FIRST15 for r in aligned_recs]
    e2e_15_mask = [r in SVDB_FIRST15 for r in e2e_recs]
    al_15 = summarize_classification(
        [y for y, m in zip(aligned_true, al_15_mask) if m],
        [y for y, m in zip(aligned_pred, al_15_mask) if m],
    )
    e2e_15 = summarize_classification(
        [y for y, m in zip(e2e_true, e2e_15_mask) if m],
        [y for y, m in zip(e2e_pred, e2e_15_mask) if m],
    )

    return {
        "records_evaluated": len(loaded_records),
        "record_ids": loaded_records,
        "detector": {
            "annotated": int(n_ann_total),
            "detected": int(n_det_total),
            "matched": int(n_tp_total),
            "sensitivity": n_tp_total / n_ann_total if n_ann_total else 0.0,
            "positive_predictivity": n_tp_total / n_det_total if n_det_total else 0.0,
            "offset_percentiles_5_50_95": (
                [float(v) for v in np.percentile(e2e_offsets, [5, 50, 95])]
                if e2e_offsets
                else [0.0, 0.0, 0.0]
            ),
        },
        "annotation_aligned_all": al_summary,
        "end_to_end_all": e2e_summary,
        "annotation_aligned_first15": al_15,
        "end_to_end_first15": e2e_15,
    }


def evaluate_resilience(bundle):
    """Measure 0.2x mid-recording drop recovery and 1e7x raw 24-bit ADC invariance on record_200."""
    path = os.path.join(ROOT, "app", "samples", "record_200.csv")
    with open(path, encoding="utf-8-sig") as fh:
        sig_200 = read_signal_frame(fh.read())["MLII_mV"].to_numpy(dtype=float)

    with open(os.path.join(ROOT, "export", "ecg_config.json"), encoding="utf-8") as fh:
        cfg = json.load(fh)
    sos_main = np.asarray(cfg["sos_main"], dtype=float)
    sos_det = np.asarray(cfg["sos_det"], dtype=float)

    mid = len(sig_200) // 2
    sig_drop = sig_200.copy()
    sig_drop[mid:] *= 0.2

    clean_peaks = portable.detect_rpeaks(portable.filtfilt(sos_main, sig_200), sos_det)
    drop_peaks = portable.detect_rpeaks(portable.filtfilt(sos_main, sig_drop), sos_det)
    out_clean = analyze_portable(sig_200, 360, bundle)
    out_drop = analyze_portable(sig_drop, 360, bundle)

    out_1e7 = analyze_portable(sig_200 * 1e7, 360, bundle)
    return {
        "record_200_0.2x_second_half": {
            "clean_second_half_peaks": int((clean_peaks >= mid).sum()),
            "rescued_second_half_peaks": int((drop_peaks >= mid).sum()),
            "clean_analyzed_beats": int(len(out_clean["peaks"])),
            "drop_analyzed_beats": int(len(out_drop["peaks"])),
        },
        "record_200_1e7x_adc": {
            "exact_peaks_match": bool(np.array_equal(out_clean["peaks"], out_1e7["peaks"])),
            "exact_pred_match": bool(np.array_equal(out_clean["pred"], out_1e7["pred"])),
            "max_proba_diff": float(np.max(np.abs(out_clean["proba"] - out_1e7["proba"]))),
            "max_scores_diff": float(np.max(np.abs(out_clean["scores"] - out_1e7["scores"]))),
        },
    }


def _print_summary(label, m):
    pc = m["per_class"]
    print(
        f"  {label:32s} | beats={m['beats']:6d} | "
        f"N={pc['N']['f1']:.3f} S={pc['S']['f1']:.3f} (P={pc['S']['precision']:.3f}, R={pc['S']['recall']:.3f}) "
        f"V={pc['V']['f1']:.3f} | Macro={m['macro_f1']:.3f} | Acc={m['accuracy']:.4f}"
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--skip-download", action="store_true", help="only use SVDB records already in data/svdb"
    )
    ap.add_argument(
        "--limit", type=int, default=0, help="optional limit on number of SVDB records (0 = all)"
    )
    ap.add_argument("--skip-ds2", action="store_true", help="skip MIT-BIH DS2 evaluation")
    ap.add_argument("--json", help="write consolidated benchmark JSON to this path")
    args = ap.parse_args()

    t0 = time.perf_counter()
    bundle = load_model()

    records = fetch_svdb_record_list()
    if args.limit > 0:
        records = records[: args.limit]
    ensure_svdb_downloaded(records, skip_download=args.skip_download)

    print(f"\n=== Evaluating SVDB ({len(records)} records, 128 Hz -> 360 Hz, zero retraining) ===")
    svdb_res = evaluate_svdb(records, bundle)
    det = svdb_res["detector"]
    print(
        f"  Detector (v3.2): Sens={det['sensitivity']:.4f} ({det['matched']}/{det['annotated']}) "
        f"PPV={det['positive_predictivity']:.4f} ({det['matched']}/{det['detected']}) "
        f"offsets={det['offset_percentiles_5_50_95']}"
    )
    _print_summary(f"SVDB aligned ({len(records)} recs)", svdb_res["annotation_aligned_all"])
    _print_summary(f"SVDB matched-beat ({len(records)} recs)", svdb_res["end_to_end_all"])
    _print_summary("SVDB aligned (first 15 recs)", svdb_res["annotation_aligned_first15"])
    _print_summary("SVDB matched-beat (first 15 recs)", svdb_res["end_to_end_first15"])

    ds2_res = None
    if not args.skip_ds2:
        print("\n=== Evaluating MIT-BIH DS2 (22 records including 202, custom 1-to-1) ===")
        raw_ds2 = evaluate_ds2(analyze_portable, bundle, DS2)
        ds2_res = {k: v for k, v in raw_ds2.items() if k not in ("y_true", "y_pred")}
        print(
            f"  Detector (v3.2): Sens={ds2_res['sensitivity']:.4f} ({ds2_res['matched']}/{ds2_res['annotated']}) "
            f"PPV={ds2_res['positive_predictivity']:.4f} ({ds2_res['matched']}/{ds2_res['detected']})"
        )
        _print_summary("DS2 matched-beat (all 22)", ds2_res)
        _print_summary("DS2 matched-beat (excl. 232)", ds2_res["excl_rec_232"])

    resilience = evaluate_resilience(bundle)
    print("\n=== Resilience Checks (record_200.csv) ===")
    print("  0.2x drop:", resilience["record_200_0.2x_second_half"])
    print("  1e7x ADC:", resilience["record_200_1e7x_adc"])

    elapsed = round(time.perf_counter() - t0, 2)
    print(f"\nCompleted in {elapsed}s")

    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        payload = {
            "version": "v3.2",
            "model": "export/ecg_model_v3.json",
            "matching": "strict 1-to-1 greedy nearest within 36 samples (100 ms)",
            "svdb": svdb_res,
            "ds2_end_to_end": ds2_res,
            "resilience": resilience,
            "runtime_seconds": elapsed,
        }
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=1)
        print("wrote", args.json)


if __name__ == "__main__":
    main()
