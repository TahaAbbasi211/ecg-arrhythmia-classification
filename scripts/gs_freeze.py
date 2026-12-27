"""Fit and select a worst-group V safeguard on development records only."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from scipy.special import expit
from scripts.gr_freeze import groups
from scripts.gs_trace import STREAMS
from scripts.rd_report import setup
from scripts.verify_assets import digest
from src.group_safety import GROUPS, features, stratum, adjust
from src.research import REPORT, save


def development():
    records = groups()
    rows = []
    seen = set()
    for fold, part in enumerate(setup()[2][1]["validation"]):
        for key in part["test"]:
            if key in seen:
                raise ValueError("Overlapping folds")
            seen.add(key)
            g, y = records[key]
            x = features(g)
            nodes = np.flatnonzero((g["base"] == 2) & (y != 4))
            # Stress every node with an isolated F vote. Use up to two other
            # high-ranked V calls as context, never the focal reference.
            order = nodes[np.argsort(-g["scores"][nodes, 0], kind="stable")]
            for i in nodes:
                context = y[order[order != i][:2]]
                n = np.count_nonzero(context == 2)
                rows.append((fold, key, stratum(g), x[i], y[i], n, len(context) - n))
    if seen != set(records):
        raise ValueError("Incomplete folds")
    return tuple(map(np.asarray, zip(*rows, strict=True)))


def fit(x, y, patient, c):
    _, index, n = np.unique(patient, return_inverse=True, return_counts=True)
    weight = 1 / n[index]
    penalty = {"alpha": 1 / c} if "alpha" in LogisticRegression().get_params() else {"C": c}
    clf = LogisticRegression(**penalty, solver="newton-cg", tol=1e-8, max_iter=500).fit(
        x, y == 2, sample_weight=weight / weight.mean()
    )
    return dict(coef=clf.coef_[0].tolist(), intercept=float(clf.intercept_[0]))


def select(score, group, patient, y):
    # The maximum across patient maxima also protects singletons. A strict
    # inequality leaves ties untouched. A group without controls abstains.
    limits, diagnostics = {}, {}
    for name in GROUPS:
        mask = group == name
        negative = mask & (y != 2)
        positive = mask & (y == 2)
        limit = float(score[negative].max()) if negative.any() else 1.0
        limits[name] = limit
        patients = np.unique(patient[positive])
        kept = [np.mean(score[positive & (patient == k)] > limit) for k in patients]
        diagnostics[name] = dict(
            records=len(np.unique(patient[mask])),
            v=int(positive.sum()),
            f=int((mask & (y == 3)).sum()),
            non_v=int(negative.sum()),
            protected=int((positive & (score > limit)).sum()),
            patient_mean=float(np.mean(kept)) if kept else 0.0,
        )
    rates = [d["patient_mean"] for d in diagnostics.values()]
    return dict(
        cutoffs=limits,
        pooled=max(limits.values()),
        groups=diagnostics,
        worst=min(rates),
        mean=float(np.mean(rates)),
    )


def calibration():
    f, patient, group, x, y, matches, conflicts = development()
    candidates = []
    for c in (0.1, 1.0, 10.0, 100.0):
        pred = np.zeros(len(y))
        for j in np.unique(f):
            train = f != j
            model = fit(x[train], y[train], patient[train], c)
            pred[~train] = expit(x[~train] @ model["coef"] + model["intercept"])
        for strength in (1, 3, 8):
            score = adjust(pred, matches, conflicts, strength)
            context = select(score, group, patient, y)
            cold = select(pred, group, patient, y)
            candidates.append(dict(c=c, strength=strength, cold=cold, **context))
    best = max(candidates, key=lambda d: (d["worst"], d["mean"]))
    return dict(
        model=dict(**fit(x, y, patient, best["c"]), **best),
        grid=[{k: d[k] for k in ("c", "strength", "worst", "mean")} for d in candidates],
    )


def protocol():
    return dict(
        source=digest(REPORT / "rw-frozen.json"),
        parent=digest(REPORT / "rw-symmetry.json"),
        streams=list(STREAMS),
        modes=["screened", "symmetric", "group_safe", "pooled", "static", "witness", "lock"],
    )


if __name__ == "__main__":
    cfg = dict(protocol=protocol(), **calibration())
    save(REPORT / "gs-frozen.json", cfg)
    print(cfg["model"])
