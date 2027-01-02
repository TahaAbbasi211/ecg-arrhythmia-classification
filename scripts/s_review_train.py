"""Fit an S review model from archived CLD events without downloading ECG recordings."""

import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from scripts.avd_train import export
from scripts.verify_assets import digest
from src.research import REPORT, save
from src.s_review import INPUTS, FIELDS, features, model_score

MODEL = REPORT / "s-review-model.json"


def sources():
    files = [
        Path("src/s_review.py"),
        Path("scripts/s_review_train.py"),
        REPORT / "cld-events.csv",
        REPORT / "cld-patients.csv",
        REPORT / "cld-frozen.json",
    ]
    return {p.as_posix(): digest(p) for p in files}


def cohort(role):
    prefix = "cld-second" if role == "second" else "cld"
    with (REPORT / f"{prefix}-patients.csv").open() as stream:
        counts = {
            (r["patient"], r["tolerance_ms"]): tuple(
                int(r[key]) for key in ("references", "adaptive_tp", "adaptive_fp")
            )
            for r in csv.DictReader(stream)
            if r["sample"] == role and r["class"] == "S"
        }
    rows = defaultdict(list)
    with (REPORT / f"{prefix}-events.csv").open() as stream:
        for r in csv.DictReader(stream):
            if r["sample"] == role and r["changed"] == "0":
                rows[r["patient"]].append(r)
    keys = sorted({k for k, _ in counts})
    if len(keys) != {"development": 715, "held": 36, "second": 24}[role] or set(rows) - set(keys):
        raise ValueError("Unexpected CLD cohort")
    for k in keys:
        for ms in ("100", "150"):
            labels = [r["ref" + ms] for r in rows[k]]
            if counts[k, ms][1:] != (labels.count("S"), sum(y not in ("Q", "S") for y in labels)):
                raise ValueError(f"Inconsistent S calls for {k} at {ms} ms")
    return keys, counts, rows


def dataset(keys, rows):
    chunks = []
    for k in keys:
        calls = rows[k]
        if not calls:
            continue
        p = np.array([int(r["peak_360hz"]) for r in calls])
        x = features(p, np.array([[float(r[n]) for n in INPUTS] for r in calls]))
        refs = np.array([[r["ref100"], r["ref150"]] for r in calls])
        chunks.append((x, refs, np.repeat(k, len(p)), p))
    return tuple(map(np.concatenate, zip(*chunks, strict=True)))


def split(keys):
    ids = np.random.default_rng(42).permutation(sorted(keys))
    return sorted(ids[143:].tolist()), sorted(ids[:143].tolist())


def train():
    keys, _, rows = cohort("development")
    fit, calibration = split(keys)
    x, ref, owner, _ = dataset(fit, rows)
    # Only consistent, scored calls contribute labels. Downweight long patient-class runs.
    keep = (ref[:, 0] == ref[:, 1]) & (ref[:, 0] != "Q") & (x[:, 0] > 0)
    x, y = x[keep], ref[keep, 0] == "S"
    _, inv, size = np.unique(
        np.char.add(owner[keep], y.astype(str)), return_inverse=True, return_counts=True
    )
    clf = HistGradientBoostingClassifier(
        max_iter=80,
        learning_rate=0.07,
        max_leaf_nodes=10,
        min_samples_leaf=24,
        l2_regularization=3,
        early_stopping=False,
        random_state=42,
    )
    clf.fit(x, y, sample_weight=1 / np.sqrt(size[inv]))
    tree = export(clf)
    cx, refs, people, _ = dataset(calibration, rows)
    score = model_score(cx, tree)
    np.testing.assert_allclose(score, clf.decision_function(cx), atol=1e-10)
    protect = (refs == "S").any(axis=1) & (cx[:, 0] > 0)
    # A strict cutoff below the weakest calibration S at either matching tolerance.
    limit = min(0.0, float(score[protect].min()) - 0.1)
    model = dict(
        fields=FIELDS,
        limit=limit,
        tree=tree,
        sources=sources(),
        fit=fit,
        calibration=calibration,
        fit_calls=len(x),
        calibration_s=int(protect.sum()),
        calibration_s_patients=len(set(people[protect])),
    )
    save(MODEL, model)
    print(len(x), model["calibration_s"], limit)


if __name__ == "__main__":
    with threadpool_limits(1):
        train()
