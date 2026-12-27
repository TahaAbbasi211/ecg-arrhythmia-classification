"""Calibrate class-specific confirmation cutoffs on development proposals only."""

import numpy as np
from sklearn.linear_model import LogisticRegression

from scripts.gr_freeze import groups
from scripts.rd_report import setup
from scripts.verify_assets import digest
from src.bandit_review import offers, features
from src.research import REPORT, save
from src.reviewer_consensus import covariates
from src.reviewer_drift import lower_probability
from src.reviewer_weighting import MODES, PARAMS


def calibration(parent):
    records = groups()
    rows = []
    patients = set()
    for fold, part in enumerate(parent["validation"]):
        expert = dict(part, rule=parent["rule"])
        for k in part["test"]:
            if k in patients:
                raise ValueError("Overlapping development partitions")
            patients.add(k)
            g, y = records[k]
            x = features(g)
            gen = offers(g, expert, "economy")
            entry = next(gen, None)
            n = hits = 0
            while entry is not None:
                i, priority = entry
                label = int(y[i])
                if label != 4:
                    rows.append(
                        (fold, int(g["base"][i]), int(label == 3), covariates(x[i], priority, n, hits))
                    )
                n += 1
                hits += int(label == 3)
                try:
                    entry = gen.send(label)
                except StopIteration:
                    break
    if patients != set(records):
        raise ValueError("Incomplete development split")
    f, b, y, x = map(np.asarray, zip(*rows, strict=True))
    pred = np.zeros(len(y))
    for j in np.unique(f):
        fit = f != j
        model = LogisticRegression(tol=1e-10).fit(x[fit], y[fit])
        pred[~fit] = model.predict_proba(x[~fit])[:, 1]
    # Stress each proposed beat with an explicit positive under moderate audits.
    scores = np.array([lower_probability(float(p), (91 / 102, 9 / 402)) for p in pred])
    limits, details = {}, {}
    for base, cap in ((0, 0.6), (2, 0.7)):
        positive = (b == base) & (y == 1)
        negative = (b == base) & (y == 0)
        if not positive.any() or not negative.any():
            raise ValueError("Missing development class")
        grid = [t / 100 for t in range(0, 71, 5) if t / 100 <= cap]
        cutoff = max(t for t in grid if np.all(scores[positive] >= t))
        limits[str(base)] = cutoff
        details[str(base)] = dict(
            positive=int(positive.sum()),
            negative=int(negative.sum()),
            protected_if_isolated=int((negative & (scores < cutoff)).sum()),
            minimum_positive=float(scores[positive].min()),
        )
    return dict(patients=len(patients), n=len(y), limits=limits, diagnostics=details)


def protocol():
    cfg, _, _ = setup()
    return dict(
        parent=digest(REPORT / "rd-comparison.json"),
        source=digest(REPORT / "rd-frozen.json"),
        params=PARAMS,
        budgets=cfg["budgets"],
        seed=cfg["seed"],
        modes=["screened", *MODES],
        scenarios=[*cfg["scenarios"], "gradual_b"],
        draws=256,
        streams=[13, 14],
    )


def main():
    cfg = protocol()
    data = calibration(setup()[2][1])
    print(data)
    save(REPORT / "rw-frozen.json", dict(protocol=cfg, development=data))


if __name__ == "__main__":
    main()
