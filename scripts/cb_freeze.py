"""Patient-held-out initialization and allocation policy selection on development only."""

from itertools import product
from threadpoolctl import threadpool_limits
from scripts.dro_report import read
from scripts.gr_freeze import groups
from scripts.verify_assets import digest
from src.bandit_review import prior, offers, schedule, MODES
from src.research import REPORT, save

# Historical Coverage workloads, except LTDB where the recovery target is Outreach.
BUDGETS = {
    "svdb": 253,
    "mitdb": 75,
    "ltdb": 48,
    "nsrdb_trim": 9,
    "ltafdb": 50,
    "slpdb": 5,
    "edb": 47,
    "leipzig": 47,
}


def replay(streams, records, budget, fair=True):
    selected = {k: [] for k in streams}
    queue = schedule(streams, budget, fair)
    action = next(queue, None)
    while action is not None:
        k, i = action
        if i in selected[k]:
            raise ValueError("Repeated action")
        selected[k].append(i)
        try:
            action = queue.send(int(records[k][1][i]))
        except StopIteration:
            break
    return selected


def config(records, fold=None):
    g = read("gr-frozen")
    d = read("ds-frozen")
    rates = g["rates"] if fold is None else g["fold_rates"][str(fold)]
    model = d["model"] if fold is None else d["folds"][str(fold)]
    return dict(
        graph=dict(rule=g["rule"], rates=rates),
        diverse=dict(rule=d["rule"], model=model),
        theta=prior(records.values()),
        pooled=prior(records.values(), False),
    )


def evaluate(partitions, rule, mode):
    hits = []
    costs = []
    for records, cfg in partitions:
        streams = {k: offers(g, dict(cfg, rule=rule), mode) for k, (g, _) in records.items()}
        selected = replay(streams, records, len(records) * 3, mode != "no_fairness")
        for k, ids in selected.items():
            hits.append(int((records[k][1][ids] == 3).sum()))
            costs.append(len(ids))
    return dict(
        cost=sum(costs),
        patients=sum(n > 0 for n in hits),
        hits=sum(hits),
        outside=sum(hits) - max(hits),
        minimum=min(costs),
    )


def main():
    records = groups()
    folds = read("rs-frozen")["patients"]
    parts = []
    for f in range(4):
        train = {k: v for k, v in records.items() if folds[k] != f}
        valid = {k: v for k, v in records.items() if folds[k] == f}
        parts.append((valid, config(train, f)))
    grid = []
    for rule in product((0.05, 0.12, 0.25, 0.5), (0.1, 0.4, 0.7), (3, 4, 5)):
        grid.append((rule, evaluate(parts, rule, "bandit")))
    rule = max((r["patients"], r["outside"], r["hits"], -r["cost"], rule) for rule, r in grid)[-1]
    result = {mode: evaluate(parts, rule, mode) for mode in MODES}
    print(rule, result, flush=True)
    save(
        REPORT / "cb-frozen.json",
        dict(
            parent=digest(REPORT / "ds-frozen.json"),
            results=digest(REPORT / "ds-summary.json"),
            budgets=BUDGETS,
            rule=rule,
            **config(records),
            validation=[dict(test=sorted(v), **c) for v, c in parts],
            grid=grid,
            development=result,
        ),
    )


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
