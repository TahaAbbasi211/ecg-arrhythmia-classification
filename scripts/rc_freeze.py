"""Fit F priors from development proposals and predefine synthetic audit scenarios."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from scripts.gr_freeze import groups
from scripts.cr_report import frozen
from scripts.verify_assets import digest
from src.bandit_review import offers, features
from src.research import REPORT, save
from src.reviewer_consensus import covariates


def train(parent):
    records = groups()
    rows, labels, patients = [], [], set()
    for part in parent["validation"]:
        settings = dict(part, rule=parent["rule"])
        for k in part["test"]:
            if k in patients:
                raise ValueError("Repeated development patient")
            patients.add(k)
            g, y = records[k]
            x = features(g)
            stream = offers(g, settings, "economy")
            entry = next(stream, None)
            n = hits = 0
            while entry is not None:
                i, priority = entry
                answer = int(y[i])
                if answer != 4:
                    rows.append(covariates(x[i], priority, n, hits))
                    labels.append(int(answer == 3))
                hits += int(answer == 3)
                n += 1
                try:
                    entry = stream.send(answer)
                except StopIteration:
                    break
    if patients != set(records):
        raise ValueError("Incomplete development split")
    model = LogisticRegression(tol=1e-10).fit(np.array(rows), labels)
    return dict(
        patients=len(patients),
        n=len(rows),
        hits=sum(labels),
        coef=model.coef_[0].tolist(),
        intercept=float(model.intercept_[0]),
    )


def main():
    cfg, parent, _, _ = frozen()
    # Multipliers apply to both miss and false-call rates in complementary strata.
    # A balanced draw from the two readers has the original single-reader error law.
    scenarios = {k: [*v, 0, 0] for k, v in {"perfect": [0, 0, 0], **cfg["scenarios"]}.items()}
    scenarios.update(specialists=[0.1, 0.02, 0, 0.5, 0.5], swapped=[0.1, 0.02, 0, -0.5, 0.5])
    result = dict(
        parent=digest(REPORT / "cr-frozen.json"),
        baseline=digest(REPORT / "cr-noise.json"),
        model=train(parent),
        rule=dict(copy=0.25, consensus=0.5, audit=0.90, urgent=0.70, per_reads=30),
        scenarios=scenarios,
        audit_f=100,
        audit_non_f=400,
        policies=["baseline", "single", "deferred", "adaptive"],
    )
    print(result)
    save(REPORT / "rc-frozen.json", result)


if __name__ == "__main__":
    main()
