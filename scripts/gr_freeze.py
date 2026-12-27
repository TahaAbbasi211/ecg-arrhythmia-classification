"""Estimate patient-balanced yield priors and freeze the acquisition rule before replay."""

from itertools import product
import numpy as np
from threadpoolctl import threadpool_limits

from scripts.dc_freeze import development
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.graph_review import MODES, build, tier, sequence
from src.research import REPORT, RUN, save


def groups():
    seeds = development()
    with np.load(RUN / "p-development.npz") as p:
        base = p["scores"].argmax(1)
    with np.load(RUN / "mt-development.npz") as data:
        g, y, w = data["patients"], data["y"], data["values"][:, :32]
    result = {}
    for patient, (d, ref) in seeds.items():
        mask = g == patient
        np.testing.assert_array_equal(y[mask][d["ids"]], ref)
        graph = build(base[mask], w[mask], d)
        result[patient] = graph, y[mask][graph["ids"]]
    return result


def rates(samples):
    # One unit of prior evidence per patient and populated tier, with mild smoothing.
    hits = np.full(4, 0.25)
    mass = np.ones(4)
    for graph, y in samples:
        strata = tier(graph)
        for k in range(4):
            keep = (strata == k) & (y != 4)
            if keep.any():
                hits[k] += np.mean(y[keep] == 3)
                mass[k] += 1
    return (hits / mass).tolist()


def path(graph, y, cfg, mode):
    stream = sequence(graph, cfg, mode)
    queries = []
    try:
        j = next(stream)
        while True:
            queries.append(j)
            j = stream.send(int(y[j]))
    except StopIteration:
        return queries


def evaluate(records, folds, priors, rule, mode):
    cost = 0
    hits = {}
    for key, (graph, y) in records.items():
        q = path(graph, y, dict(rule=rule, rates=priors[folds[key]]), mode)
        cost += len(q)
        hits[key] = int((y[q] == 3).sum())
    n = sum(hits.values())
    return dict(
        cost=cost,
        hits=n,
        patients=sum(v > 0 for v in hits.values()),
        outside_largest=n - max(hits.values()),
        outside208=n - hits["mitdb-208"],
    )


def main():
    records = groups()
    folds = read("rs-frozen")["patients"]
    priors = {part: rates(r for k, r in records.items() if folds[k] != part) for part in range(4)}
    grid = []
    for rule in product(
        (0, 0.25, 0.5, 0.75), (2, 3, 4, 5), (0.40, 0.45, 0.5, 0.52, 0.535, 0.55, 0.57, 0.60, 0.65)
    ):
        row = evaluate(records, folds, priors, rule, "graph")
        grid.append((rule, row))
    choices = [
        (row["patients"], row["outside_largest"], row["hits"], -row["cost"], rule)
        for rule, row in grid
        if row["cost"] <= len(records) * 3.5
    ]
    rule = max(choices)[-1]
    results = {name: evaluate(records, folds, priors, rule, name) for name in MODES}
    print(rule, results, flush=True)
    save(
        REPORT / "gr-frozen.json",
        dict(
            parent=digest(REPORT / "dc-frozen.json"),
            prior=digest(REPORT / "dc-summary.json"),
            primary="graph",
            rule=rule,
            rates=rates(records.values()),
            fold_rates=priors,
            development=results,
            grid=grid,
        ),
    )


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
