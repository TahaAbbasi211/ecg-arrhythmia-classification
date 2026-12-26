"""Exploratory follow-up. Reuse identical active labels with separate F templates."""

import argparse
import json
from threadpoolctl import threadpool_limits

from scripts.al_study import collect, init_review, select_rule, evaluate, load, SOURCES, ROOT
from scripts.verify_assets import digest
from src.active_review import features, BUDGETS, consensus, INTERMEDIATE, STRATEGIES
from src.research import REPORT, save


def simulate(x, z, p, valid, scores, ask, strategy="active"):
    begin = min(len(p), len(p) // 5 + 3)
    results = {}
    pool = init_review(x, z, p, valid, scores)
    for budget in BUDGETS:
        while len(pool.history) < budget:
            i = pool.next(strategy)
            if i is None:
                break
            pool.observe(i, ask(i))
        for mode, semi in (("active", True), ("verified", False)):
            results[f"{mode}_{budget}"] = features(pool, x, z, p, valid, begin, semi=semi, exemplar=True)
    return results, {strategy: [(int(i), int(pool.labels[i])) for i in pool.history]}


def guarded(*args):
    values, traces = simulate(*args)
    results = {}
    for b in BUDGETS:
        joint = consensus(values[f"active_{b}"], values[f"verified_{b}"])
        for mode in ("shot", "centroid", "intermediate"):
            results[f"{mode}_{b}"] = joint
    return results, traces


def controls(*args):
    results, traces = {}, {}
    for strategy in STRATEGIES:
        values, trace = simulate(*args, strategy=strategy)
        traces.update(trace)
        for b in BUDGETS:
            if strategy == "active":
                results[f"verified_{b}"] = values[f"verified_{b}"]
                results[f"semi_{b}"] = values[f"active_{b}"]
            else:
                results[f"{strategy}_{b}"] = consensus(values[f"active_{b}"], values[f"verified_{b}"])
    return results, traces


def main(db, prefix="follow"):
    cfg, _ = load()
    if digest(ROOT / db / "index.json") != cfg["cohorts"][db]:
        raise ValueError("Changed cohort")
    output = {}
    protocol = REPORT / "al-exemplar.json"
    original = json.loads((REPORT / f"al-{db}.json").read_text())
    simulator = {"guard": guarded, "follow": simulate, "controls": controls}[prefix]
    for arm, rows in collect(db, simulator).items():
        if db == "development" and prefix == "follow":
            rule, n = select_rule(rows)
            print(rule, n, flush=True)
            save(protocol, dict(rule=rule, eligible=n, parent=digest(REPORT / "al-frozen.json")))
        frozen = json.loads(protocol.read_text())
        if frozen["parent"] != digest(REPORT / "al-frozen.json"):
            raise ValueError("Changed parent")
        rule = frozen["rule"]
        if prefix == "controls":
            rule = {k: INTERMEDIATE for k in ("verified", "semi", *STRATEGIES)}
        if prefix == "guard":
            rule = dict(
                shot=json.loads((REPORT / "shot-frozen.json").read_text())["rule"],
                centroid=cfg["rule"],
                intermediate=INTERMEDIATE,
            )
        result = evaluate(rows, rule)
        assert result["keys"] == original[arm]["keys"]
        for tr, old in zip(result.pop("traces"), original[arm]["traces"], strict=True):
            for name, path in tr.items():
                assert [list(t) for t in path] == old[name]
        print(db, arm, [m["by_truth"].tolist() for m in result["models"].values()], flush=True)
        output[arm] = result
    save(REPORT / f"al-{prefix}-{db}.json", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--guard", dest="prefix", action="store_const", const="guard")
    group.add_argument("--controls", dest="prefix", action="store_const", const="controls")
    parser.set_defaults(prefix="follow")
    parser.add_argument("sources", nargs="+", choices=("development", *SOURCES))
    with threadpool_limits(1):
        args = parser.parse_args()
        for db in args.sources:
            main(db, args.prefix)
