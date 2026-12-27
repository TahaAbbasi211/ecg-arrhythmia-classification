"""Reference replay and sequential doubly robust checks under known simulated logging."""

import argparse
import numpy as np
from scripts.cb_report import frozen as cb_frozen, inputs, measure
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.bandit_review import schedule, offers, features
from src.conservative_review import MODES, EXPLORATORY, context, gate, estimate, model_arrays
from src.research import REPORT, save
from src.review_dr import audit


def frozen():
    cfg = read("cr-frozen")
    parent, sources, _ = cb_frozen()
    old = read("cb-summary")
    if (
        cfg["parent"] != digest(REPORT / "cb-frozen.json")
        or cfg["results"] != digest(REPORT / "cb-summary.json")
        or old["frozen"] != cfg["parent"]
        or cfg["budgets"]
        != {db: r["methods"]["economy"]["selected"] for db, r in old["cohorts"].items()}
    ):
        raise ValueError("Changed comparator or budgets")
    return cfg, parent, sources, old


class Cache:
    """Memoize proposals by observed replies. The policy never receives reference labels."""

    def __init__(self, graphs, parent, cfg):
        self.graphs = graphs
        self.parent = parent
        self.model = model_arrays(cfg["model"])
        self.x = {k: features(g) for k, g in graphs.items()}
        self.rule = cfg["rule"]
        self.cache = {}

    def offer(self, k, h):
        key = k, h
        if key not in self.cache:
            g = self.graphs[k]
            stream = offers(g, self.parent, "economy")
            entry = next(stream, None)
            for i, y in h:
                if entry is None or entry[0] != i:
                    raise ValueError("Off-policy history")
                try:
                    entry = stream.send(y)
                except StopIteration:
                    entry = None
            stats = estimate(context(g, self.x[k], *entry, h), self.model) if entry is not None else None
            self.cache[key] = entry, stats
        return self.cache[key]

    def stream(self, k, mode):
        h = ()
        while True:
            entry, stats = self.offer(k, h)
            if entry is None:
                return
            choice = gate(self.graphs[k], entry, h, stats, self.rule, mode)
            if choice is None:
                return
            y = yield choice
            h += ((choice[0], y),)


def direct(cache, records, before, cfg, mode, budget):
    streams = {k: cache.stream(k, mode) for k in records}
    queue = schedule(streams, budget)
    pending = next(queue, None)
    histories = {k: () for k in records}
    selected = {k: [] for k in records}
    actions, rewards, values = [], [], []
    dev = cfg["development"]["economy"]
    rate = np.array([dev["hits"], dev["patients"]]) / dev["cost"]
    while pending is not None:
        k, i = pending
        g, y = records[k]
        seen = any(v == 3 for _, v in histories[k])
        p = cache.offer(k, histories[k])[1][2].copy()
        if seen:
            p[1] = 0
        # A development-only continuation estimate, without looking ahead in the logged queue.
        remaining = budget - len(actions) - 1
        values.append([remaining + 1, *(p + remaining * rate).tolist()])
        actions.append([k, int(g["ids"][i])])
        answer = int(y[i])
        rewards.append([1, int(answer == 3), int(answer == 3 and not seen)])
        selected[k].append(i)
        histories[k] += ((i, answer),)
        try:
            pending = queue.send(answer)
        except StopIteration:
            break
    return measure(records, before, selected), dict(actions=actions, rewards=rewards, values=values)


def cohort(db, cfg, parent, sources, old):
    records, before = inputs(db, sources)
    cache = Cache({k: g for k, (g, _) in records.items()}, parent, cfg)
    budget = cfg["budgets"][db]
    methods = {}
    logs = {}
    for mode in (*MODES, *EXPLORATORY):
        r, log = direct(cache, records, before, cfg, mode, budget)
        if mode == "economy":
            # The prior report also contains paired prefixes against three earlier policies.
            prior = old["cohorts"][db]["methods"]["economy"]
            if r != {k: v for k, v in prior.items() if k != "matched"}:
                raise ValueError("Economy mismatch")
        if mode in cfg["logging"]:
            logs[mode] = log
        methods[mode] = r
    for mode, r in methods.items():
        a, b = set(methods["economy"]["hits"]), set(r["hits"])
        r.update(gained=sorted(b - a), lost=sorted(a - b))
    rng = np.random.default_rng([cfg["seed"], list(cfg["budgets"]).index(db)])
    arms = cfg["logging"]
    draws = rng.choice(list(arms), size=cfg["draws"], p=list(arms.values())).tolist()
    dr = audit(logs, arms, draws)
    return dict(methods=methods, dr=dr)


def totals(rows):
    methods = {}
    for m in (*MODES, *EXPLORATORY):
        parts = [r["methods"][m] for r in rows.values()]
        methods[m] = dict(
            **{a: sum(v[a] for v in parts) for a in ("selected", "correct", "patients", "at_least_two")},
            gained=sum(len(v["gained"]) for v in parts),
            lost=sum(len(v["lost"]) for v in parts),
        )
    return methods


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    settings = frozen()
    rows = {}
    for db in settings[0]["budgets"]:
        rows[db] = cohort(db, *settings)
        print(
            db,
            {k: (r["selected"], r["correct"], r["patients"]) for k, r in rows[db]["methods"].items()},
            flush=True,
        )
    total = totals(rows)
    print(total)
    result = dict(frozen=digest(REPORT / "cr-frozen.json"), cohorts=rows, total=total)
    if args.write:
        save(REPORT / "cr-summary.json", result)
    if result != read("cr-summary"):
        raise ValueError("Summary drift")


if __name__ == "__main__":
    main()
