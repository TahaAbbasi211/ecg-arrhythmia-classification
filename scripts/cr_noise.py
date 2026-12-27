"""Paired sequential stress tests. Synthetic reader errors modify future actions."""

import argparse
import numpy as np
from scripts.cr_report import Cache, frozen, inputs
from scripts.verify_assets import digest
from scripts.dro_report import read
from src.conservative_review import verified_queue, needs_second
from src.research import REPORT, save

POLICIES = {
    "economy": ("economy", False),
    "conservative": ("conservative", False),
    "redundant": ("redundant", False),
    "double": ("conservative", True),
    "protected": ("conservative", "protected"),
}
FIELDS = (
    "reads",
    "second",
    "true_f",
    "false_f",
    "patients",
    "lost",
    "harm_n",
    "harm_s",
    "harm_v",
    "disagreement",
    "unconfirmed",
    "access_two",
)


def reply(y, u, scenario, base):
    miss, fp, _ = scenario
    if y == 4:
        return 4
    if y == 3:
        return (int(base) if base in (0, 2) else 2) if u < miss else 3
    return 3 if u < fp else int(y)


def simulate(cache, records, budget, policy, scenario, uniforms, reference):
    mode, double = POLICIES[policy]
    streams = {k: cache.stream(k, mode) for k in records}
    queue = verified_queue(streams, budget, double, cache.graphs)
    pending = next(queue, None)
    reads = seconds = tp = fp = conflicts = 0
    by_patient = set()
    harm = [0, 0, 0]
    cost = dict.fromkeys(records, 0)
    waiting = False
    while pending is not None:
        k, i, stage = pending
        g, y = records[k]
        true = int(y[i])
        base = int(g["base"][i])
        # Copying the first read models common-mode confusion on the same morphology.
        u, v, w = uniforms[k][i]
        answer = reply(true, u if stage == 1 or w < scenario[2] else v, scenario, base)
        reads += 1
        if stage == 1:
            cost[k] += 1
        else:
            seconds += 1
            conflicts += int(answer != 3)
        waiting = stage == 1 and answer == 3 and needs_second(double, base)
        if answer == 3 and not waiting:
            if true == 3:
                tp += 1
                by_patient.add(k)
            else:
                fp += 1
                if true == base and true < 3:
                    harm[true] += 1
        try:
            pending = queue.send(answer)
        except StopIteration:
            break
    return [
        reads,
        seconds,
        tp,
        fp,
        len(by_patient),
        len(reference - by_patient),
        *harm,
        conflicts,
        int(waiting),
        sum(c >= 2 for c in cost.values()),
    ]


def aggregate(a):
    rows = np.asarray(a)
    out = {}
    for i, k in enumerate(FIELDS):
        values = rows[:, i]
        out[k] = dict(mean=float(values.mean()), interval=np.percentile(values, [2.5, 97.5]).tolist())
    out["any_false"] = float((rows[:, 3] > 0).mean())
    out["any_lost"] = float((rows[:, 5] > 0).mean())
    return out


def evaluate(db, settings, summary, draws):
    cfg, parent, sources, _ = settings
    records, _ = inputs(db, sources)
    cache = Cache({k: g for k, (g, _) in records.items()}, parent, cfg)
    ref = summary["cohorts"][db]["methods"]["economy"]
    budget = cfg["budgets"][db]
    reference = set(ref["hits"])
    rng = np.random.default_rng([cfg["seed"], list(cfg["budgets"]).index(db), 9])
    scenarios = {"perfect": [0, 0, 0], **cfg["scenarios"]}
    result = {name: {p: [] for p in POLICIES} for name in scenarios}
    for j in range(draws):
        uniforms = {k: rng.random((len(y), 3)) for k, (_, y) in records.items()}
        for name, scenario in scenarios.items():
            for policy in POLICIES:
                if name == "perfect" and j:
                    row = result[name][policy][0]
                else:
                    row = simulate(cache, records, budget, policy, scenario, uniforms, reference)
                result[name][policy].append(row)
    for mode in ("economy", "conservative", "redundant"):
        r = summary["cohorts"][db]["methods"][mode]
        assert result["perfect"][mode][0][:6] == [r["selected"], 0, r["correct"], 0, r["patients"], 0]
    return result


def summarize(episodes):
    summary = {}
    for name, methods in episodes.items():
        summary[name] = {k: aggregate(v) for k, v in methods.items()}
        a = np.array(methods["conservative"])
        for k in ("double", "protected", "redundant", "economy"):
            diff = np.array(methods[k]) - a
            summary[name][k]["delta_vs_conservative"] = {
                field: dict(
                    mean=float(diff[:, j].mean()),
                    interval=np.percentile(diff[:, j], [2.5, 97.5]).tolist(),
                )
                for j, field in enumerate(FIELDS[:6])
            }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    settings = frozen()
    cfg = settings[0]
    summary = read("cr-summary")
    if summary["frozen"] != digest(REPORT / "cr-frozen.json"):
        raise ValueError("Changed inputs")
    results = {}
    total = {}
    for db in cfg["budgets"]:
        rows = evaluate(db, settings, summary, cfg["draws"])
        results[db] = summarize(rows)
        for name, methods in rows.items():
            for k, v in methods.items():
                total.setdefault(name, {})
                total[name][k] = total[name].get(k, 0) + np.array(v)
        print(db, flush=True)
    stats = summarize(total)
    report = dict(summary=digest(REPORT / "cr-summary.json"), cohorts=results, all=stats)
    if args.write:
        save(REPORT / "cr-noise.json", report)
    if report != read("cr-noise"):
        raise ValueError("Noise replay drift")
    for name, policies in stats.items():
        for k, r in policies.items():
            print(name, k, [round(r[field]["mean"], 2) for field in FIELDS])


if __name__ == "__main__":
    main()
