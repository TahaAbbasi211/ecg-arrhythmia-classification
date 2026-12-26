"""Exploratory follow-up. Reuse identical active labels with separate F templates."""

import argparse
import json
from threadpoolctl import threadpool_limits

from scripts.al_study import collect, init_review, select_rule, evaluate, load, SOURCES, ROOT
from scripts.verify_assets import digest
from src.active_review import features, BUDGETS, consensus
from src.research import REPORT, save


def simulate(x, z, p, valid, scores, ask):
    begin = min(len(p), len(p) // 5 + 3)
    results = {}
    pool = init_review(x, z, p, valid, scores)
    for budget in BUDGETS:
        while len(pool.history) < budget:
            i = pool.next()
            if i is None:
                break
            pool.observe(i, ask(i))
        for mode, semi in (("active", True), ("verified", False)):
            results[f"{mode}_{budget}"] = features(pool, x, z, p, valid, begin, semi=semi, exemplar=True)
    return results, {"active": [(int(i), int(pool.labels[i])) for i in pool.history]}


def guarded(*args):
    values, traces = simulate(*args)
    results = {}
    for b in BUDGETS:
        joint = consensus(values[f"active_{b}"], values[f"verified_{b}"])
        for mode in ("shot", "centroid", "intermediate"):
            results[f"{mode}_{b}"] = joint
    return results, traces


def main(db, guard=False):
    cfg, _ = load()
    if digest(ROOT / db / "index.json") != cfg["cohorts"][db]:
        raise ValueError("Changed cohort")
    output = {}
    protocol = REPORT / "al-exemplar.json"
    original = json.loads((REPORT / f"al-{db}.json").read_text())
    for arm, rows in collect(db, guarded if guard else simulate).items():
        if db == "development" and not guard:
            rule, n = select_rule(rows)
            print(rule, n, flush=True)
            save(protocol, dict(rule=rule, eligible=n, parent=digest(REPORT / "al-frozen.json")))
        frozen = json.loads(protocol.read_text())
        if frozen["parent"] != digest(REPORT / "al-frozen.json"):
            raise ValueError("Changed parent")
        rule = frozen["rule"]
        if guard:
            rule = dict(
                shot=json.loads((REPORT / "shot-frozen.json").read_text())["rule"],
                centroid=cfg["rule"],
                intermediate=[0.6, 0.1, 0.9, 0.05],
            )
        result = evaluate(rows, rule)
        assert result["keys"] == original[arm]["keys"]
        for tr, old in zip(result.pop("traces"), original[arm]["traces"], strict=True):
            assert [list(t) for t in tr["active"]] == old["active"]
        print(db, arm, [m["by_truth"].tolist() for m in result["models"].values()], flush=True)
        output[arm] = result
    prefix = "guard" if guard else "follow"
    save(REPORT / f"al-{prefix}-{db}.json", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--guard", action="store_true")
    parser.add_argument("sources", nargs="+", choices=("development", *SOURCES))
    with threadpool_limits(1):
        args = parser.parse_args()
        for db in args.sources:
            main(db, args.guard)
