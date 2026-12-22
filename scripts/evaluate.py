"""Evaluate the frozen bundle. Protocols A, B and D share the same record evaluator."""

import csv
import json
from pathlib import Path
import numpy as np
import wfdb
from scripts.evaluate_ds2 import match_peaks_1to1, DS2
from scripts.train_v3 import DS1, fast_filtfilt_sos
from scripts.verify_assets import verify
from src import portable, pipeline
from src.datasets import spec, validate
from src.metrics import bootstrap, metrics, curves, matrix, mean, ratio
from src.research import CFG, REPORT, save


def protocols():
    patient = json.loads(Path("configs/patients.json").read_text())
    train = {patient[str(r)] for r in DS1}
    strict = [str(r) for r in DS2 if patient[str(r)] not in train]
    if (
        set(DS1) & set(DS2)
        or set(map(str, DS2)) - set(strict) != {"202"}
        or len({patient[r] for r in strict}) != 21
        or len(train) != 22
    ):
        raise ValueError("Check patient mapping and split")
    return strict


def compare(a, y, out):
    pairs = match_peaks_1to1(a, out["peaks"], CFG["tolerance"])
    i, j = np.array(pairs, int).reshape(-1, 2).T
    keep = y[j] < 4
    truth = y[j[keep]]
    pred = out["pred"][i[keep]]
    cm = matrix(truth, pred)
    full = np.pad(cm, ((0, 1), (0, 1)))
    full[:4, 4] = np.bincount(y, minlength=5)[:4] - cm.sum(1)
    full[4, :4] = np.bincount(out["pred"], minlength=4) - np.bincount(out["pred"][i], minlength=4)
    return dict(
        matched=cm, full=full, truth=truth, scores=out["scores"][i[keep]], classified_matches=len(i)
    )


def record(db, key, bundle):
    name = str(Path(spec(db)["path"]) / key)
    r = wfdb.rdrecord(name)
    ann = wfdb.rdann(name, "atr")
    x = r.p_signal[:, r.sig_name.index("MLII") if db == "mitdb" else 0]
    raw = portable.to_360hz(portable.sanitize_signal(x, r.fs), r.fs)
    main, det = pipeline._load_sos()
    sig = fast_filtfilt_sos(main, raw)
    idx = [i for i, s in enumerate(ann.symbol) if s in pipeline.AAMI_MAP]
    a = np.rint(ann.sample[idx] * 360.0 / r.fs).astype(int)
    y = np.array(["NSVFQ".index(pipeline.AAMI_MAP[ann.symbol[i]]) for i in idx])
    peaks = portable.detect_rpeaks(sig, det, filter_fn=fast_filtfilt_sos)
    pairs = match_peaks_1to1(a, peaks, CFG["tolerance"])
    offsets = np.array([int(peaks[i] - a[j]) for i, j in pairs])
    out = pipeline._classify(sig, peaks, bundle)
    ref = pipeline._classify(sig, a, bundle)
    labels = y[np.searchsorted(a, ref["peaks"])]
    m = labels < 4
    return dict(
        key=key,
        hours=len(x) / r.fs / 3600,
        ann=len(a),
        det=len(peaks),
        classified=len(out["peaks"]),
        offsets=offsets,
        aligned=matrix(labels[m], ref["pred"][m]),
        **compare(a, y, out),
    )


def summarize(rows, unit):
    hours = sum(r["hours"] for r in rows)
    d = {k: sum(r[k] for r in rows) for k in ("ann", "det", "classified", "classified_matches")}
    err = np.concatenate([r["offsets"] for r in rows])
    d.update(
        matches=len(err),
        sensitivity=ratio(len(err), d["ann"]),
        ppv=ratio(len(err), d["det"]),
        mae_ms=float(np.abs(err).mean() / 0.36) if len(err) else None,
        legacy_sensitivity=ratio(d["classified_matches"], d["ann"]),
        legacy_ppv=ratio(d["classified_matches"], d["classified"]),
    )
    result = dict(hours=hours, detection=d, unit=unit)
    for k in ("matched", "aligned", "full"):
        cms = [r[k] for r in rows]
        result[k] = metrics(sum(cms), hours)
        if len(rows) > 1:
            result[k]["bootstrap95"] = bootstrap(cms, CFG["bootstrap"], CFG["seed"])
            result[k]["mean_unit_macro_f1"] = mean(metrics(c)["macro_f1"] for c in cms)
    result["matched"]["curves"] = curves(
        np.concatenate([r["truth"] for r in rows]), np.vstack([r["scores"] for r in rows])
    )
    return result


def evaluate():
    verify()
    strict = protocols()
    bundle = pipeline.load_model()
    for db, keys in [("mitdb", list(map(str, DS2))), ("svdb", spec("svdb")["records"])]:
        validate(db)
        rows = []
        unit = "patient" if db == "mitdb" else "record"
        for key in keys:
            rows.append(record(db, key, bundle))
            print(db, key, flush=True)
        for tag, group in (
            [("A", rows), ("B", [r for r in rows if r["key"] in strict])]
            if db == "mitdb"
            else [("D", rows)]
        ):
            result = summarize(group, unit)
            result["records"] = {r["key"]: summarize([r], unit) for r in group}
            save(REPORT / f"{tag}.json", result)
            with (REPORT / f"{tag}.csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(
                    [
                        "record",
                        "annotated",
                        "detected",
                        "classified",
                        "matched_nsvf",
                        "matched_macro",
                        "full_macro",
                        "S_support",
                        "S_f1",
                    ]
                )
                for key, d in result["records"].items():
                    m = d["matched"]
                    s = m["classes"]["S"]
                    w.writerow(
                        [
                            key,
                            *[d["detection"][k] for k in ("ann", "det", "classified")],
                            m["events"],
                            m["macro_f1"],
                            d["full"]["macro_f1"],
                            s["support"],
                            s["f1"],
                        ]
                    )
            print(tag, result["matched"]["macro_f1"])


if __name__ == "__main__":
    evaluate()
