"""Descriptive patient-level sensitivity of the unchanged V suppression rule."""

from pathlib import Path
import csv
import numpy as np
from scripts.pnm_report import REPORT, save, digest, TOLS


def paired(rows):
    # Columns are old TP, old FP, new TP, new FP, reference count.
    a = np.asarray(rows, dtype=int)

    def precision(w):
        tp, fp, new_tp, new_fp, _ = w.T
        return new_tp / (new_tp + new_fp).clip(1) - tp / (tp + fp).clip(1)

    rng = np.random.default_rng(42)
    weights = rng.multinomial(len(a), np.full(len(a), 1 / len(a)), size=20000)
    samples = weights @ a
    # Exclude resamples that have no predictions in either arm.
    valid = (samples[:, :2].sum(1) > 0) & (samples[:, 2:4].sum(1) > 0)
    removed = a[:, 1] - a[:, 3]
    total = a.sum(0)
    return dict(
        patients=len(rows),
        before_tp=total[0],
        before_fp=total[1],
        after_tp=total[2],
        after_fp=total[3],
        support=total[4],
        patients_with_fp=int((a[:, 1] > 0).sum()),
        patients_with_tp=int((a[:, 0] > 0).sum()),
        fewer_fp=int((removed > 0).sum()),
        patients_losing_v=int((a[:, 0] > a[:, 2]).sum()),
        without_largest=removed.sum() - removed.max(),
        precision_gain=precision(total),
        usable_resamples=valid.sum(),
        percentiles=np.percentile(precision(samples[valid]), [2.5, 97.5], axis=0),
    )


def run():
    data = {}
    files = [Path("scripts/pnm_sensitivity.py")]
    for tag in ("pnm", "pnm-confirmation"):
        path = REPORT / f"{tag}-patients.csv"
        files.append(path)
        with path.open() as stream:
            for e in csv.DictReader(stream):
                if e["class"] == "V" and e["sample"] in ("held", "confirmation"):
                    key = (e["sample"], e["patient"], e["tolerance_ms"], e["arm"])
                    data[key] = [int(e[k]) for k in ("tp", "fp", "references")]
    results = {}
    for role in ("held", "confirmation", "pooled"):
        cases = sorted({(s, k) for s, k, _, _ in data if role in ("pooled", s)})
        results[role] = {}
        for _, ms in TOLS:
            rows = []
            for s, k in cases:
                old, new = [data[s, k, str(ms), arm] for arm in ("previous", "restored")]
                if old[2] != new[2]:
                    raise ValueError("Reference support changed")
                rows.append(old[:2] + new)
            results[role][str(ms)] = paired(rows)
    save(
        REPORT / "pnm-sensitivity.json",
        dict(sources={p.as_posix(): digest(p) for p in files}, groups=results, seed=42, draws=20000),
    )


if __name__ == "__main__":
    run()
