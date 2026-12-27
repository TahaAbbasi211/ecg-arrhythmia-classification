"""Freeze a diversity selector and a long-budget sensitivity analysis using development only."""

from itertools import product
from pathlib import Path
from threadpoolctl import threadpool_limits
from scripts.dro_report import read
from scripts.gr_freeze import groups
from scripts.verify_assets import digest
from src.diverse_review import fit, sequence, MODES
from src.research import REPORT, save


FILES = {"edb": Path("configs/edb.json"), "leipzig": Path("configs/conformal-leipzig.json")}


def path(graph, y, cfg, mode):
    stream = sequence(graph, cfg, mode)
    queries = []
    try:
        i = next(stream)
        while True:
            queries.append(i)
            i = stream.send(int(y[i]))
    except StopIteration:
        return queries


def evaluate(records, folds, priors, rule, mode):
    costs = []
    hits = []
    for k, (g, y) in records.items():
        q = path(g, y, dict(rule=rule, model=priors[folds[k]]), mode)
        costs.append(len(q))
        hits.append(int((y[q] == 3).sum()))
    return dict(
        cost=sum(costs), patients=sum(n > 0 for n in hits), hits=sum(hits), outside=sum(hits) - max(hits)
    )


def main():
    records = groups()
    folds = read("rs-frozen")["patients"]
    priors = {f: fit(r for k, r in records.items() if folds[k] != f) for f in range(4)}
    grid = []
    for rule in product(
        (0.08, 0.2, 0.4, 0.8), (2, 3, 4), (0.0, 0.02, 0.025, 0.03, 0.035, 0.04, 0.05), (6, 8)
    ):
        row = evaluate(records, folds, priors, rule, "diverse")
        grid.append((rule, row))
    choices = [
        (r["patients"], r["outside"], r["hits"], -r["cost"], rule)
        for rule, r in grid
        if r["cost"] <= len(records) * 3.5
    ]
    rule = max(choices)[-1]
    result = {mode: evaluate(records, folds, priors, rule, mode) for mode in MODES}
    print(rule, result, priors, flush=True)
    save(
        REPORT / "ds-frozen.json",
        dict(
            parent=digest(REPORT / "gr-frozen.json"),
            prior=digest(REPORT / "gr-summary.json"),
            sources={db: digest(file) for db, file in FILES.items()},
            rule=rule,
            model=fit(records.values()),
            folds=priors,
            development=result,
            grid=grid,
        ),
    )


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
