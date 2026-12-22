"""Cross-fitted sensitivity to shortening the recording. Keep patient boundaries."""

import json
from pathlib import Path
import numpy as np
import wfdb
from threadpoolctl import threadpool_limits

from scripts.s_data import extract
from scripts.s_guard import aggregate
from scripts.s_select import counts
from scripts.s_study import development_data
from src.datasets import spec, validate
from src.pipeline import AAMI_MAP
from src.research import CFG, REPORT, fit, save
from src.s_specialist import bounded, context, design, grouped_features, stability, train


def windows(key, seconds):
    path = str(Path(spec("mitdb")["path"]) / str(key))
    record = wfdb.rdrecord(path)
    ann = wfdb.rdann(path, "atr")
    signal = record.p_signal[:, record.sig_name.index("MLII")]
    idx = [i for i, s in enumerate(ann.symbol) if s in AAMI_MAP]
    a = ann.sample[idx]
    y = np.array(["NSVFQ".index(AAMI_MAP[ann.symbol[i]]) for i in idx])
    size = seconds * 360
    # Compare exactly 30 minutes per subject for every duration.
    if len(signal) < 1800 * 360 or record.fs != 360:
        raise ValueError(key)
    parts = []
    for start in range(0, 1800 * 360, size):
        m = (a >= start) & (a < start + size)
        x, labels, missed = extract(signal[start : start + size], a[m] - start, y[m])
        z = context(x) if len(x) else np.empty((0, 43))
        damp = stability(x) if len(x) else np.empty(0)
        parts.append((x, labels, missed, z, damp))
    return (
        np.vstack([v[0] for v in parts]),
        np.concatenate([v[1] for v in parts]),
        sum(v[2] for v in parts),
        np.vstack([v[3] for v in parts]),
        np.concatenate([v[4] for v in parts]),
    )


def evaluate():
    validate("mitdb")
    data = development_data()
    x, y, g, dx, dy, dg = [data[k] for k in ("x", "y", "g", "dx", "dy", "dg")]
    f = design("rr_extra", dx, grouped_features(dx, dg, context))
    folds = json.loads((REPORT / "s-nested.json").read_text())["folds"]
    groups = {sec: {} for sec in (10, 60, 300)}
    for fold in folds:
        test = fold["outer"]
        a = ~np.isin(g, test)
        b = ~np.isin(dg, test)
        hgb = fit(x[a], y[a])
        trees = [train(m, f[b], dy[b]) for m in ("rr_small", "rr_extra")]
        for key in test:
            for sec, records in groups.items():
                samples, truth, missed, z, damp = windows(key, sec)
                p = hgb.predict_proba(samples) * CFG["weights"][:3]
                base = p.argmax(1)
                features = design("rr_extra", samples, z)
                scores = np.mean([m.predict_proba(features)[:, 1] for m in trees], axis=0) * damp
                pred = bounded(
                    np.column_stack((base, p[:, 1] / (p[:, 0] + p[:, 1]), scores)), fold["selected"]
                )
                np.testing.assert_array_equal(base == 2, pred == 2)
                records[str(key)] = {
                    name: counts(truth, v, missed)
                    for name, v in (("reference", base), ("candidate", pred))
                }
            print(key, flush=True)
    for sec, records in groups.items():
        if set(records) != set(map(str, np.unique(g))):
            raise ValueError("Missing subject")
        save(REPORT / f"s-{sec}s.json", aggregate(records))


if __name__ == "__main__":
    with threadpool_limits(2):
        evaluate()
