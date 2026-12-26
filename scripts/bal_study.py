"""Freeze a review cost on out-of-fold patients and replay the five external sources."""

import argparse
import json
import numpy as np
from threadpoolctl import threadpool_limits

from scripts.bal_cache import CACHE, ROOT, OUT, SOURCES, sha
from scripts.al_study import load
from scripts.dro_report import read
from scripts.frec_metrics import measure, paired
from scripts.verify_assets import digest
from src.bayesian_review import schedule, decide, INTERMEDIATE, LATE_RULE, horizon
from src.research import REPORT, save

COSTS = (0.04, 0.08, 0.12, 0.16, 0.20, 0.24)


def inputs(db):
    cfg, _ = load()
    index = json.loads((CACHE / db / "index.json").read_text())
    parent = ROOT / db / "index.json"
    if digest(parent) != cfg["cohorts"][db] or json.loads(parent.read_text()) != [
        {k: v for k, v in x.items() if k != "scores"} for x in index
    ]:
        raise ValueError("Cache manifest drift")
    for row in index:
        file = row["file"]
        paths = [root / db / file for root in (OUT, ROOT, CACHE)]
        for path, key in zip(paths, ("sha256", "embedding", "scores"), strict=True):
            if sha(path) != row[key]:
                raise ValueError("Patient data changed")
        with np.load(paths[0]) as a, np.load(paths[1]) as b, np.load(paths[2]) as c:
            yield row, (a["x"], dict(b), a["prior"], a["valid"], c["scores"]), a["y"], a["cm"]


def variants(cost):
    return dict(
        adaptive=dict(cost=cost),
        prefix=dict(mode="prefix", cost=cost),
        no_shape=dict(mode="no_shape", cost=cost),
        no_bayes=dict(mode="no_bayes", cost=cost),
        fixed5=dict(mode="fixed", limit=5),
        fixed10=dict(mode="fixed", limit=10),
        fixed15=dict(mode="fixed"),
        exhaustive=dict(cost=0.0),
    )


def run(db, policies, corroborate=False):
    groups = {}
    old = read(f"al-{db}")
    for meta, args, y, cm in inputs(db):
        arm = meta["arm"]
        units = groups.setdefault(arm, [])
        key = meta["patient"]
        trace = old[arm]["traces"][len(units)]["active"]
        assert old[arm]["keys"][len(units)] == key
        _, _, p, v, _ = args
        n = len(p)
        f = np.flatnonzero((y == 3) & v)
        missed = f[(f >= meta["begin"]) & (p[f] == 0)]
        ceiling = [int((f < meta["stop"]).sum()), len(missed), int((missed >= horizon(n, 10) + 3).sum())]
        decisions = {}
        results = {}
        for name, policy in policies.items():
            path, reason, pending = schedule(*args, y.__getitem__, **policy)
            assert pending is None and [r[:2] for r in path[:5]] == trace[:5]
            history = tuple(row[0] for row in path)
            if history not in decisions:
                decisions[history] = decide(*args, path, corroborate=corroborate)
            idx, begin = decisions[history]
            assert (idx >= begin).all() and (p[idx] == 0).all() and v[idx].all()
            results[name] = dict(
                path=path, reason=reason, begin=begin, changes=[[int(i), int(y[i])] for i in idx]
            )
        units.append((key, cm, ceiling, results))
    return {arm: aggregate(db, arm, units, policies) for arm, units in groups.items()}


def aggregate(db, arm, units, policies):
    before = np.stack([r[1] for r in units])
    out = dict(keys=[r[0] for r in units], ceiling=[r[2] for r in units], models={})
    for name in policies:
        logs = [r[3][name] for r in units]
        switches = np.stack([np.bincount([y for _, y in log["changes"]], minlength=6) for log in logs])
        ignored = int(switches[:, 4].sum())
        switches[:, 4] = 0
        m = measure(before.sum(0), switches.sum(0))
        m.update(
            by_unit=switches,
            ignored=ignored,
            logs=logs,
            paired=paired(before, switches),
            benefit=int((switches[:, 3] > 0).sum()),
            outside_largest=int(switches[:, 3].sum() - switches[:, 3].max()),
            harmed_N=int((switches[:, 0] > 0).sum()),
            labels=sum(len(log["path"]) for log in logs),
            supported=sum({0, 3} <= {r[1] for r in log["path"]} for log in logs),
        )
        out["models"][name] = m
        print(db, arm, name, m["labels"], m["supported"], m["by_truth"], flush=True)
    if "fixed5" in policies:
        ref = read(f"al-guard-{db}")[arm]
        np.testing.assert_array_equal(
            out["models"]["fixed5"]["by_unit"], ref["models"]["intermediate_5"]["by_unit"]
        )
    return out


def freeze():
    grid = {str(c): dict(cost=c) for c in COSTS}
    trial = run("development", grid)["full"]

    def objective(k):
        m = trial["models"][k]
        return (
            -m["lost_N"],
            -m["extra_false_F"] - m["ignored"],
            m["benefit"],
            m["outside_largest"],
            m["recovered"],
            -m["labels"],
            float(k),
        )

    cost = float(max(grid, key=objective))
    best = trial["models"][str(cost)]
    if best["extra_false_F"] or best["ignored"]:
        raise ValueError("No clean development setting")
    policies = variants(cost)
    print("Selected", cost, flush=True)
    dev = run("development", policies)
    assert dev["full"]["models"]["adaptive"]["logs"] == trial["models"][str(cost)]["logs"]
    for name, m in trial["models"].items():
        m.pop("logs")
    save(REPORT / "bal-development.json", dev)
    save(
        REPORT / "bal-frozen.json",
        dict(
            cost=cost,
            policies=policies,
            grid=trial["models"],
            rule=INTERMEDIATE,
            late_rule=LATE_RULE,
            parent=digest(REPORT / "al-frozen.json"),
            cohorts={d: digest(CACHE / d / "index.json") for d in ("development", *SOURCES)},
        ),
    )


def protocol():
    cfg = read("bal-frozen")
    if (
        cfg["parent"] != digest(REPORT / "al-frozen.json")
        or tuple(cfg["rule"]) != INTERMEDIATE
        or tuple(cfg["late_rule"]) != LATE_RULE
        or cfg["policies"] != variants(cfg["cost"])
    ):
        raise ValueError("Frozen review configuration changed")
    return cfg


def replay(db, follow=False):
    cfg = protocol()
    if digest(CACHE / db / "index.json") != cfg["cohorts"][db]:
        raise ValueError("Score cache changed")
    if follow:
        primary = read(f"bal-{db}")
        controls = {k: cfg["policies"][k] for k in ("adaptive", "no_bayes", "no_shape", "exhaustive")}
        data = run(db, controls, corroborate=True)
        for arm, result in data.items():
            assert result["keys"] == primary[arm]["keys"]
            for name, m in result["models"].items():
                for log, ref in zip(m["logs"], primary[arm]["models"][name]["logs"], strict=True):
                    for field in ("path", "reason", "begin"):
                        assert log.pop(field) == ref[field]
        save(REPORT / f"bal-follow-{db}.json", data)
    else:
        save(REPORT / f"bal-{db}.json", run(db, cfg["policies"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("sources", nargs="+", choices=("freeze", "development", *SOURCES))
    args = parser.parse_args()
    if args.follow and "freeze" in args.sources or not args.follow and "development" in args.sources:
        parser.error("Use freeze for development or --follow development")
    with threadpool_limits(1):
        for db in args.sources:
            freeze() if db == "freeze" else replay(db, args.follow)
