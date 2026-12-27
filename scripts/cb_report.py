"""Compare sequential policies at fixed shared budgets and equal patient-specific prefixes."""

import argparse
import numpy as np
from scripts.cb_freeze import BUDGETS, replay
from scripts.dro_report import read
from scripts.ds_report import inputs, frozen as parent, equal_prefix
from scripts.mt_report import assess
from scripts.verify_assets import digest
from scripts.vft_metrics import summary
from src.bandit_review import MODES, CAP, offers, EXPLORATORY
from src.diverse_review import sequence as diverse
from src.graph_review import sequence as graph
from src.research import REPORT, save

BASELINES = ("coverage", "outreach", "diverse")


def frozen():
    cfg = read("cb-frozen")
    d, g, sources = parent()
    if (
        cfg["parent"] != digest(REPORT / "ds-frozen.json")
        or cfg["results"] != digest(REPORT / "ds-summary.json")
        or cfg["budgets"] != BUDGETS
        or cfg["graph"] != {k: g[k] for k in ("rule", "rates")}
        or cfg["diverse"] != {k: d[k] for k in ("model", "rule")}
    ):
        raise ValueError("Changed inputs")
    folds = read("rs-frozen")["patients"]
    if len(cfg["validation"]) != 4 or any(
        set(row["test"]) != {k for k, v in folds.items() if v == f}
        for f, row in enumerate(cfg["validation"])
    ):
        raise ValueError("Changed validation folds")
    return cfg, sources, read("ds-summary")


def baseline(g, cfg, mode):
    """Offer prior queues round-robin, without looking up future replies."""
    stream = graph(g, cfg["graph"], mode) if mode == "coverage" else diverse(g, cfg["diverse"], mode)
    j = next(stream, None)
    n = 0
    while j is not None:
        reply = yield j, -n
        n += 1
        try:
            j = stream.send(reply)
        except StopIteration:
            break


def run(records, cfg, mode, limit):
    policy = baseline if mode in BASELINES else offers
    streams = {k: policy(g, cfg, mode) for k, (g, _) in records.items()}
    return replay(streams, records, limit, mode != "no_fairness")


def measure(records, before, selected):
    queues = []
    trace = {}
    hits = {}
    for k, (g, y) in records.items():
        ids = selected[k]
        if len(set(ids)) != len(ids) or len(ids) > CAP:
            raise ValueError("Invalid trace")
        trace[k] = g["ids"][ids].tolist()
        queues.append([(int(g["base"][i]), int(y[i])) for i in ids])
        n = int((y[ids] == 3).sum())
        if n:
            hits[k] = n
    result = assess(before, queues, True)
    if not (result["protected"] and result["precision_preserved"] and result["added_fp"] == 0):
        raise ValueError("Invalid decision")
    costs = np.array([len(v) for v in trace.values()])
    return dict(
        result,
        requests=trace,
        hits=hits,
        minimum=int(costs.min()),
        unserved=int((costs == 0).sum()),
        at_least_two=int((costs >= 2).sum()),
        maximum=int(costs.max()),
        outside_two=sum(hits.values()) - sum(sorted(hits.values(), reverse=True)[:2]),
    )


def stability(records, cfg, limit):
    """Repeat allocation after omitting each patient at the same per-patient average limit."""
    n = len(records)
    budget = round(limit * (n - 1) / n)
    results = {}
    for left in records:
        keep = {k: v for k, v in records.items() if k != left}
        results[left] = {}
        for mode in ("coverage", "outreach", "bandit", "economy"):
            chosen = run(keep, cfg, mode, budget)
            hits = [int((keep[k][1][q] == 3).sum()) for k, q in chosen.items()]
            results[left][mode] = [sum(map(len, chosen.values())), sum(hits), sum(v > 0 for v in hits)]
    return dict(budget=budget, omitted=results)


def report(db, cfg, sources, prior):
    records, before = inputs(db, sources)
    original = prior[db]["perfect_confirmation"]
    if summary(before.sum(0)) != prior[db]["automatic"]:
        raise ValueError("Changed automatic comparator")
    limit = cfg["budgets"][db]
    if limit != original["outreach" if db == "ltdb" else "coverage"]["selected"]:
        raise ValueError("Unexpected budget")
    methods = {}
    for mode in (*BASELINES, *MODES, *EXPLORATORY):
        selected = run(records, cfg, mode, limit)
        r = measure(records, before, selected)
        if mode in BASELINES:
            old = original[mode]
            if any(old["requests"][k][: len(v)] != v for k, v in r["requests"].items()) or r[
                "selected"
            ] != min(limit, old["selected"]):
                raise ValueError("Baseline queue drift")
        else:
            r["matched"] = {
                b: equal_prefix(records, methods[b]["requests"], r["requests"]) for b in BASELINES
            }
        methods[mode] = r
    curves = {}
    for pct in (80, 90):
        budget = limit * pct // 100
        curves[pct] = {}
        for mode in (*BASELINES, "bandit", "frugal", "reserve", "economy"):
            r = measure(records, before, run(records, cfg, mode, budget))
            curves[pct][mode] = [r[k] for k in ("selected", "correct", "patients", "at_least_two")]
    return dict(
        patients=len(records),
        budget=limit,
        methods=methods,
        leave_one_out=stability(records, cfg, limit) if db in ("leipzig", "edb", "ltdb") else None,
        reduced={str(k): v for k, v in curves.items()},
    )


def totals(rows, keys):
    return {
        mode: [
            sum(rows[db]["methods"][mode][k] for db in keys)
            for k in ("selected", "correct", "patients", "unserved", "at_least_two", "outside_largest")
        ]
        for mode in next(iter(rows.values()))["methods"]
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    settings = frozen()
    rows = {}
    for db in BUDGETS:
        rows[db] = report(db, *settings)
        print(db, totals(rows, [db]), flush=True)
    total = totals(rows, BUDGETS)
    result = dict(
        cohorts=rows,
        all=total,
        external=totals(rows, ("edb", "leipzig")),
        frozen=digest(REPORT / "cb-frozen.json"),
    )
    print("all", total, flush=True)
    if args.write:
        save(REPORT / "cb-summary.json", result)
    if read("cb-summary") != result:
        raise ValueError("Replay drift")
