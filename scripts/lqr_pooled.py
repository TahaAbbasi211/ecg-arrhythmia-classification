"""Descriptive pooled counts and sensitivity across the two frozen evaluations."""

import csv
import json
from pathlib import Path
import numpy as np
from scripts.lqr_sensitivity import paired, REPORT, digest
from scripts.lqr_report import ARMS
from src.research import save


def counts():
    ledgers = {}
    with (REPORT / "lqr-patients.csv").open() as stream:
        for r in csv.DictReader(stream):
            if r["sample"] == "independent" and r["class"] == "V":
                ledgers[r["patient"], r["tolerance_ms"], r["arm"]] = [
                    int(r[n]) for n in ("tp", "fp", "references")
                ]
    extra = json.loads((REPORT / "lqr-replication.json").read_text())
    if {k for k, _, _ in ledgers}.intersection(extra["records"]):
        raise ValueError("Repeated patient in pooled results")
    for k, row in extra["records"].items():
        for ms, modes in row.items():
            for arm, c in modes.items():
                cm = np.asarray(c)
                ledgers[k, ms, arm] = [cm[2, 2], cm[:, 2].sum() - cm[2, 2], cm[2].sum()]
    return ledgers


def summarize(x):
    tp, fp, support = x.sum(0)
    return dict(
        correct=tp, false_positive=fp, support=support, recall=tp / support, precision=tp / (tp + fp)
    )


if __name__ == "__main__":
    data = counts()
    keys = sorted({k for k, _, _ in data})
    results = {}
    for ms in ("100", "150"):
        arrays = {arm: np.array([data[k, ms, arm] for k in keys]) for arm in ARMS}
        largest = np.argmax(arrays["combined"][:, 0] - arrays["previous"][:, 0])
        results[ms] = dict(
            all={arm: summarize(x) for arm, x in arrays.items()},
            excluded=keys[largest],
            without_largest={arm: summarize(np.delete(x, largest, axis=0)) for arm, x in arrays.items()},
            sensitivity=paired(arrays["previous"], arrays["combined"]),
        )
    files = [
        REPORT / "lqr-patients.csv",
        REPORT / "lqr-replication.json",
        Path("scripts/lqr_pooled.py"),
        Path("scripts/lqr_sensitivity.py"),
    ]
    save(
        REPORT / "lqr-pooled.json",
        dict(
            sources={p.as_posix(): digest(p) for p in files},
            columns=["recall_gain", "precision_gain"],
            resamples=20000,
            seed=42,
            pooled=results,
        ),
    )
