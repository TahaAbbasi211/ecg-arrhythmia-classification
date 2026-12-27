"""Choose conservative risk limits on four patient-held-out development partitions."""

from itertools import product
from threadpoolctl import threadpool_limits
from scripts.gr_freeze import groups
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.bandit_review import offers, features
from src.conservative_review import training_trace, fit, model_arrays, context, estimate, gate
from src.research import REPORT, save


def path(g, y, parent, model):
    stream = offers(g, parent, "economy")
    entry = next(stream, None)
    x = features(g)
    history = []
    decisions = []
    while entry is not None:
        i, priority = entry
        pred = estimate(context(g, x, i, priority, history), model)
        decisions.append((entry, history.copy(), pred))
        history.append((i, int(y[i])))
        try:
            entry = stream.send(history[-1][1])
        except StopIteration:
            break
    return decisions


def evaluate(records, paths, rule, mode):
    cost = hits = helped = 0
    for k, options in paths.items():
        g, y = records[k]
        recovered = 0
        for entry, history, pred in options:
            if gate(g, entry, history, pred, rule, mode) is None:
                break
            cost += 1
            recovered += int(y[entry[0]] == 3)
        hits += recovered
        helped += int(recovered > 0)
    return dict(cost=cost, hits=hits, patients=helped)


def main():
    records = groups()
    parent = read("cb-frozen")
    paths = {}
    traces = []
    for row in parent["validation"]:
        cfg = dict(row, rule=parent["rule"])
        train = [training_trace(g, y, cfg) for k, (g, y) in records.items() if k not in row["test"]]
        model = model_arrays(fit(train))
        for k in row["test"]:
            g, y = records[k]
            paths[k] = path(g, y, cfg, model)
            traces.append(training_trace(g, y, cfg))
    if set(paths) != set(records):
        raise ValueError("Incomplete development split")
    baseline = evaluate(records, paths, None, "economy")
    grid = []
    for rule in product(
        (0.05, 0.10, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0), (0.25, 0.5, 1.0), (0.05,)
    ):
        grid.append((rule, evaluate(records, paths, rule, "conservative")))
    valid = [
        (-r["cost"], rule[1], -rule[0], rule)
        for rule, r in grid
        if r["patients"] == baseline["patients"] and r["hits"] == baseline["hits"]
    ]
    rule = max(valid)[-1] if valid else (0, 1.0, 0.05)
    result = {
        k: evaluate(records, paths, rule, k)
        for k in ("economy", "conservative", "strict", "compact", "tail", "no_guard", "no_margin")
    }
    print(rule, result, flush=True)
    save(
        REPORT / "cr-frozen.json",
        dict(
            parent=digest(REPORT / "cb-frozen.json"),
            results=digest(REPORT / "cb-summary.json"),
            rule=rule,
            grid=grid,
            development=result,
            model=fit(traces),
            seed=13417,
            draws=256,
            logging={"economy": 0.3, "conservative": 0.3, "compact": 0.2, "tail": 0.2},
            budgets={
                k: r["methods"]["economy"]["selected"] for k, r in read("cb-summary")["cohorts"].items()
            },
            scenarios={
                "mild": [0.05, 0.005, 0],
                "moderate": [0.1, 0.02, 0],
                "correlated": [0.1, 0.02, 0.5],
                "stress": [0.2, 0.05, 0],
            },
        ),
    )


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
