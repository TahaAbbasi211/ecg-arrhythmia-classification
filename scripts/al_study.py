"""Freeze and replay nested active-review budgets on the exact few-shot evaluation suffixes."""

import argparse
from itertools import product
import json
import numpy as np
from threadpoolctl import threadpool_limits
from scripts.al_cache import ROOT
from scripts.shot_data import OUT, SOURCES
from scripts.dro_data import sha
from scripts.frec_metrics import measure, paired
from scripts.verify_assets import digest
from src.active_review import Review, features, choose, BUDGETS, STRATEGIES
from src.ns_rhythm import predict
from src.research import REPORT, RUN, save

GRID = (
    (0.4, 0.6, 0.75, 0.85),
    (0.0, 0.1, 0.2, 0.3, 0.5),
    (0.75, 0.85, 0.9, 0.95),
    (0.0, 0.01, 0.03, 0.05),
)
RANKERS = ("primary", "exclude")


def rankers():
    result = []
    info = json.loads((REPORT / "al-training.json").read_text())
    for name in RANKERS:
        file = RUN / f"al-{name}.json"
        if digest(file) != info["models"][name]["folds"][-1]["sha256"]:
            raise ValueError("Ranker changed")
        result.append(json.loads(file.read_text()))
    return result


def rank(x, models):
    if not len(x):
        return np.empty((0, 2))
    return np.column_stack([predict(m, x) for m in models])


def init_review(x, z, p, valid, scores):
    stop = len(p) // 5
    return Review(x[:stop], {k: v[:stop] for k, v in z.items()}, p[:stop], valid[:stop], scores)


def simulate(x, z, p, valid, scores, ask):
    """The oracle callback exposes just one requested prefix label at a time."""
    begin = min(len(p), len(p) // 5 + 3)
    results = {}
    traces = {}
    for policy in STRATEGIES:
        pool = init_review(x, z, p, valid, scores)
        for budget in BUDGETS:
            while len(pool.history) < budget:
                i = pool.next(policy)
                if i is None:
                    break
                pool.observe(i, ask(i))
            key = f"{policy}_{budget}"
            results[key] = features(pool, x, z, p, valid, begin)
            if policy == "active":
                results[f"verified_{budget}"] = features(pool, x, z, p, valid, begin, semi=False)
                results[f"fixed_{budget}"] = results[key]
                if budget == 15:
                    results["uncapped_15"] = results[key]
        traces[policy] = [(int(i), int(pool.labels[i])) for i in pool.history]
    return results, traces


def collect(db, simulator=simulate):
    models = rankers() if db != "development" else None
    if models is None:
        oof = np.column_stack([np.load(RUN / f"al-{k}.npy") for k in RANKERS])
    rows = {}
    for meta in json.loads((ROOT / db / "index.json").read_text()):
        source = OUT / db / meta["file"]
        file = ROOT / db / meta["file"]
        if sha(source) != meta["sha256"] or sha(file) != meta["embedding"]:
            raise ValueError("Cache changed")
        with np.load(source) as a, np.load(file) as b:
            x, y, p, valid = a["x"], a["y"], a["prior"], a["valid"]
            z = dict(b)
            stop = meta["stop"]
            if stop != len(p) // 5 or meta["begin"] != min(len(p), stop + 3):
                raise ValueError("Changed split")
            scores = rank(x[:stop], models) if models is not None else oof[a["index"][:stop]]
            results, traces = simulator(x, z, p, valid, scores, y[:stop].__getitem__)
            rows.setdefault(meta["arm"], []).append((meta["patient"], a["cm"], results, traces, y, p))
    return rows


def select_rule(rows):
    # Optimize patient coverage at the largest budget, then across all budgets.
    options = []
    candidates = []
    for key, _, values, _, y, _ in rows:
        for budget in BUDGETS:
            v = values[f"active_{budget}"]
            eligible = (
                (v["similarity"] >= min(GRID[0]))
                & (v["margin"] >= min(GRID[1]))
                & (v["shape"] >= min(GRID[2]))
                & (v["contrast"] >= min(GRID[3]))
            )
            if eligible.any():
                candidates.append(
                    (budget, key, {k: a[eligible] for k, a in v.items() if isinstance(a, np.ndarray)}, y)
                )
    for rule in product(*GRID):
        sizes = []
        for budget, key, v, y in candidates:
            ids = choose(v, rule)
            if (y[ids] != 3).any():
                break
            if len(ids):
                sizes.append((budget, len(ids)))
        else:
            main = [n for b, n in sizes if b == 15]
            if main:
                options.append(
                    (len(main), sum(main) - max(main), len(sizes), sum(n for _, n in sizes), rule)
                )
    if not options:
        raise ValueError("No pure development rule")
    return max(options)[-1], len(options)


def evaluate(rows, rule):
    cm = np.stack([r[1] for r in rows])
    out = dict(keys=[r[0] for r in rows], traces=[r[3] for r in rows], models={})
    for key in rows[0][2]:
        changes = []
        propagated = []
        ignored = 0
        for _, _, values, _, y, p in rows:
            v = values[key]
            thresholds = rule[key.split("_")[0]] if isinstance(rule, dict) else rule
            if key.startswith("fixed_"):
                thresholds = (0.6, 0.3, 0.95, 0.05)
            ids = choose(v, thresholds, cap=len(p) + 1 if key == "uncapped_15" else 3)
            if len(np.unique(ids)) != len(ids) or (ids < len(p) // 5 + 3).any() or p[ids].any():
                raise ValueError("Invalid change")
            counts = np.bincount(y[ids], minlength=6)
            ignored += int(counts[4])
            counts[4] = 0
            changes.append(counts)
            propagated.append(v["propagated"])
        s = np.stack(changes)
        result = measure(cm.sum(0), s.sum(0))
        result.update(
            by_unit=s,
            pseudo=propagated,
            ignored=ignored,
            benefit=int((s[:, 3] > 0).sum()),
            outside_largest=int(s[:, 3].sum() - s[:, 3].max()),
        )
        if key.startswith("active_") or isinstance(rule, dict):
            result["paired"] = paired(cm, s)
        out["models"][key] = result
    return out


def freeze():
    rows = collect("development")["full"]
    rule, n = select_rule(rows)
    print(rule, n, flush=True)
    data = evaluate(rows, rule)
    for k, v in data["models"].items():
        print(k, v["by_truth"], v["benefit"])
    cfg = dict(
        primary="active_15",
        rule=rule,
        grid=GRID,
        eligible=n,
        variants=list(data["models"]),
        parent=digest(REPORT / "shot-frozen.json"),
        training=digest(REPORT / "al-training.json"),
        cohorts={db: digest(ROOT / db / "index.json") for db in ("development", *SOURCES)},
    )
    save(REPORT / "al-development.json", dict(full=data))
    save(REPORT / "al-frozen.json", cfg)


def load():
    cfg = json.loads((REPORT / "al-frozen.json").read_text())
    if cfg["parent"] != digest(REPORT / "shot-frozen.json") or cfg["training"] != digest(
        REPORT / "al-training.json"
    ):
        raise ValueError("Invalid training run")
    return cfg, rankers()


def replay(db):
    cfg, _ = load()
    if db not in SOURCES or cfg["cohorts"][db] != digest(ROOT / db / "index.json"):
        raise ValueError("Invalid cohort")
    output = {}
    for arm, rows in collect(db).items():
        result = evaluate(rows, cfg["rule"])
        if list(result["models"]) != cfg["variants"]:
            raise ValueError("Policy drift")
        print(db, arm, [result["models"][f"active_{k}"]["by_truth"] for k in BUDGETS], flush=True)
        output[arm] = result
    save(REPORT / f"al-{db}.json", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", choices=("freeze", *SOURCES))
    with threadpool_limits(1):
        for db in parser.parse_args().sources:
            freeze() if db == "freeze" else replay(db)
