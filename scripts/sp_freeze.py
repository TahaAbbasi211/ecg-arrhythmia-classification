"""Fit only on development. Constrain the new action using the earlier paired replays."""

import numpy as np
from sklearn.linear_model import LogisticRegression
from scripts.gr_freeze import groups
from scripts.dro_report import read
from scripts.sp_trace import NEW, STREAM, budgets, records_for, traces
from scripts.verify_assets import digest
from src.safe_improvement import design, score
from src.research import REPORT, save

HISTORY = (17, 18, 19)


def training():
    rows = []
    for g, y in groups().values():
        v = (g["base"] == 2) & (y != 4)
        if v.any():
            rows.append(
                (
                    design(g)[v],
                    np.select([y[v] == 2, y[v] == 3], [0, 1], 2),
                    np.full(v.sum(), 1 / v.sum()),
                )
            )
    return [np.concatenate(a) for a in zip(*rows, strict=True)]


def fit(x, y, w, c):
    penalty = {"alpha": 1 / c} if "alpha" in LogisticRegression().get_params() else {"C": c}
    clf = LogisticRegression(**penalty, solver="newton-cg", tol=1e-8, max_iter=500)
    clf.fit(x, y, sample_weight=w / w.mean())
    np.testing.assert_array_equal(clf.classes_, [0, 1, 2])
    return dict(coef=clf.coef_.tolist(), intercept=clf.intercept_.tolist(), ratio=40, f_cost=2, c=c)


def constrain(gain, truth, weight, priority):
    # A single harmful incremental veto in any historical patient raises the floor.
    threshold = float(gain[truth != 2].max(initial=0.0)) + 1e-8
    return dict(
        threshold=threshold,
        retained=int(weight[gain > threshold].sum()),
        screened_deficits=int(priority[gain > threshold].sum()),
        eligible=int(weight.sum()),
        unconstrained_bad=int(weight[(gain > 0) & (truth != 2)].sum()),
    )


def calibrate(models):
    parent = read("gs-frozen")["model"]
    pool = []
    for db in budgets():
        if db == NEW:
            continue
        records, _ = records_for(db)
        screened, history = np.concatenate([traces(db, s) for s in HISTORY], axis=2)
        for j, (g, y) in enumerate(records.values()):
            s, d, r = np.nonzero(history[..., 0] == j)
            ep = s * history.shape[1] + d
            _, nodes, first, second, accepted = history[s, d, r].T
            _, eligible, _ = score(g, nodes, first, second, accepted, parent, models[0], ep)
            if eligible.any():
                ids, inverse, counts = np.unique(
                    nodes[eligible], return_inverse=True, return_counts=True
                )
                # Count cases where Screened did not change this original V.
                a, b, c = np.nonzero((screened[..., 0] == j) & (screened[..., 4] == 1))
                changed = (a * history.shape[1] + b) * len(y) + screened[a, b, c, 1]
                deficit = ~np.isin(ep[eligible] * len(y) + nodes[eligible], changed)
                priority = np.bincount(inverse, weights=deficit)
                # With eligibility fixed, the counterfactual score depends on the node only.
                n = len(ids)
                gains = [
                    score(g, ids, np.full(n, 3), np.full(n, -1), np.ones(n), parent, m, np.arange(n))[2]
                    for m in models
                ]
                pool.append(np.column_stack([y[ids], counts, priority, *gains]))
    y, w, priority, *predictions = np.concatenate(pool).T
    grid = [
        dict(c=m["c"], ratio=m["ratio"], **constrain(p, y, w, priority))
        for m, p in zip(models, predictions, strict=True)
    ]
    best = max(
        range(len(grid)),
        key=lambda i: (grid[i]["screened_deficits"], grid[i]["retained"], grid[i]["ratio"]),
    )
    return dict(model=dict(models[best], threshold=grid[best]["threshold"]), grid=grid)


def protocol():
    return dict(
        parent=digest(REPORT / "gs-summary.json"),
        development=digest(REPORT / "gs-frozen.json"),
        new=digest(REPORT / "sp-ltafdb.json"),
        history=list(HISTORY),
        stream=STREAM,
        budgets=budgets(),
        references=["screened", "symmetric"],
        alpha=0.05,
        loss_probability_margin=0.05,
        endpoint="any V precision, recall or F1 decline, true F loss or extra false F in any scenario of a draw",
        correction="one-sided exact binomial upper limit, Bonferroni over 177 records times two references",
        acceptance="no observed decline and upper limit below margin against both references, plus complete V support",
        scenarios=read("rw-frozen")["protocol"]["scenarios"],
        draws=256,
    )


if __name__ == "__main__":
    data = training()
    models = [fit(*data, c) for c in (0.1, 1.0, 10.0, 100.0)]
    result = calibrate([dict(m, ratio=r) for m in models for r in (40, 20, 10, 5, 2)])
    print(result["grid"])
    save(REPORT / "sp-frozen.json", dict(protocol=protocol(), **result))
