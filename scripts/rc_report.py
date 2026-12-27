"""Replay reader routing against the archived single-review noise experiments."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
from scripts.cr_noise import reply
from scripts.cr_report import Cache, frozen, inputs
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.research import REPORT, save
from src.reviewer_consensus import EXPLORATORY, covariates, probability, reliability, route, stratum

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
    "access_two",
    "primary_a",
    "primary_b",
)


def settings():
    cfg = read("rc-frozen")
    if (
        cfg["parent"] != digest(REPORT / "cr-frozen.json")
        or cfg["baseline"] != digest(REPORT / "cr-noise.json")
        or read("cr-summary")["frozen"] != cfg["parent"]
        or read("cr-noise")["summary"] != digest(REPORT / "cr-summary.json")
    ):
        raise ValueError("Changed comparator")
    return cfg


def panel(scenario, cfg):
    miss, fp, copy, actual, audited = scenario
    nf, nn = cfg["audit_f"], cfg["audit_non_f"]
    rows, truth = [], {}
    for group in ("nv", "other"):
        for r in ("A", "B"):
            direction = -1 if (r == "A") == (group == "nv") else 1
            scale = 1 + direction * audited
            fn, false = round(nf * miss * scale), round(nn * fp * scale)
            rows.append((r, group, nf - fn, fn, false, nn - false))
            effect = 1 + direction * actual
            truth[group, r] = (miss * effect, fp * effect, copy)
    return reliability(rows), truth


def predictor(cache, model):
    @lru_cache(maxsize=16384)
    def predict(k, h, i):
        (node, priority), _ = cache.offer(k, h)
        if node != i:
            raise ValueError("Mismatched candidate")
        row = covariates(cache.x[k][i], priority, len(h), sum(v == 3 for _, v in h))
        return probability(row, model)

    return predict


def run(cache, predict, records, budget, readers, truth, rule, mode, uniforms, reference):
    cases = []
    selector = "conservative" if mode == "baseline" else "redundant"
    if mode == "baseline":
        mode = "single"
    streams = {k: cache.stream(k, selector) for k in records}
    queue = route(streams, cache.graphs, predict, budget, readers, rule, cases, mode)
    entry = next(queue, None)
    reads = 0
    while entry is not None:
        case, reader, stage = entry
        k, i = case.key, case.node
        g, y = records[k]
        base = int(g["base"][i])
        scenario = truth[stratum(base), reader]
        u, v, w = uniforms[k][i]
        answer = reply(int(y[i]), u if stage == 1 else v, scenario, base)
        if stage == 2 and w < scenario[2]:
            answer = case.first
        reads += 1
        try:
            entry = queue.send(answer)
        except StopIteration:
            break

    if reads > budget or reads != len(cases) + sum(c.second is not None for c in cases):
        raise ValueError("Read accounting failed")
    tp = fp = conflicts = a = 0
    harm = [0, 0, 0]
    cost = dict.fromkeys(records, 0)
    hits = set()
    for c in cases:
        k, i = c.key, c.node
        cost[k] += 1
        a += int(c.reader == "A")
        conflicts += int(c.second is not None and (c.first == 3) != (c.second == 3))
        if not c.accepted:
            continue
        if 3 not in (c.first, c.second) or (mode not in EXPLORATORY and c.second not in (None, 3)):
            raise ValueError("No F confirmation")
        g, labels = records[k]
        if labels[i] == 3:
            hits.add(k)
            tp += 1
        else:
            fp += 1
            if labels[i] < 3 and labels[i] == g["base"][i]:
                harm[int(labels[i])] += 1
    return [
        reads,
        reads - len(cases),
        tp,
        fp,
        len(hits),
        len(reference - hits),
        *harm,
        conflicts,
        sum(n >= 2 for n in cost.values()),
        a,
        len(cases) - a,
    ], hits


def evaluate(db, draws, repeat=False):
    cfg = settings()
    policies = [*cfg["policies"], *EXPLORATORY]
    parent, cb, sources, _ = frozen()
    records, _ = inputs(db, sources)
    cache = Cache({k: g for k, (g, _) in records.items()}, cb, parent)
    predict = predictor(cache, cfg["model"])
    reference = set(read("cr-summary")["cohorts"][db]["methods"]["economy"]["hits"])
    budget = parent["budgets"][db]
    rng = np.random.default_rng([parent["seed"], list(parent["budgets"]).index(db), 10 if repeat else 9])
    panels = {k: panel(s, cfg) for k, s in cfg["scenarios"].items()}
    if repeat:
        panels = {"moderate": panels["moderate"]}
    output = {k: {p: [] for p in policies} for k in panels}
    for j in range(draws):
        uniforms = {k: rng.random((len(y), 3)) for k, (_, y) in records.items()}
        for name, (readers, truth) in panels.items():
            results = output[name]
            if j and name == "perfect":
                for rows in results.values():
                    rows.append(rows[0])
                continue
            # Reader-agnostic baseline uses the marginal error rates of a balanced panel.
            control = panels["moderate"] if name in ("specialists", "swapped") else panels[name]
            for mode in policies:
                v, hits = run(
                    cache,
                    predict,
                    records,
                    budget,
                    *(control if mode == "baseline" else (readers, truth)),
                    cfg["rule"],
                    mode,
                    uniforms,
                    reference,
                )
                if mode == "baseline":
                    baseline = hits
                results[mode].append(v + [len(baseline - hits), len(hits - baseline)])
    if not repeat and draws == parent["draws"]:
        old = read("cr-noise")["cohorts"][db]
        for name, methods in output.items():
            stats = old.get(name, old["moderate"])
            for p, prior in (("baseline", "conservative"), ("single", "redundant")):
                if p == "single" and name not in old:
                    continue
                for i, key in enumerate(FIELDS[:11]):
                    if np.mean(np.array(methods[p])[:, i]) != stats[prior][key]["mean"]:
                        raise ValueError(f"{db} {name} {p} drift in {key}")
    print(db, flush=True)
    return output


def summarize(rows, detailed=False):
    result = {}
    for name, methods in rows.items():
        result[name] = {}
        for mode, values in methods.items():
            a = np.asarray(values)
            keys = (
                FIELDS[:11]
                if mode == "baseline"
                else (*FIELDS, "lost_vs_baseline", "gained_vs_baseline")
            )
            stats = {k: float(a[:, i].mean()) for i, k in enumerate(keys)}
            stats["any_false"] = float((a[:, 3] > 0).mean())
            if detailed and mode != "baseline":
                for other in ("baseline", "single"):
                    if other == mode:
                        continue
                    d = a[:, :5] - np.asarray(methods[other])[:, :5]
                    stats["paired_vs_" + other] = {
                        key: dict(
                            mean=float(x.mean()),
                            interval=np.percentile(x, [2.5, 97.5]).tolist(),
                            mcse=float(x.std(ddof=1) / np.sqrt(len(x))),
                        )
                        for key, x in zip(FIELDS[:5], d.T, strict=True)
                    }
            result[name][mode] = stats
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    parent = frozen()[0]
    draws = parent["draws"]
    dbs = list(parent["budgets"])
    results, total = {}, {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        repeat = [pool.submit(evaluate, db, 512, True) for db in dbs]
        for db, rows in zip(dbs, pool.map(evaluate, dbs, [draws] * len(dbs)), strict=True):
            results[db] = summarize(rows)
            for name, methods in rows.items():
                dest = total.setdefault(name, {})
                for k, v in methods.items():
                    dest[k] = dest.get(k, 0) + np.array(v)
    stats = summarize(total, True)
    extra = {p: sum(np.array(job.result()["moderate"][p]) for job in repeat) for p in stats["moderate"]}
    report = dict(
        frozen=digest(REPORT / "rc-frozen.json"),
        draws=draws,
        all=stats,
        cohorts=results,
        repeat_draws=512,
        repeat=summarize({"moderate": extra}, True)["moderate"],
    )
    if args.write:
        save(REPORT / "rc-summary.json", report)
    if read("rc-summary") != report:
        raise ValueError("Routing replay drift")
    for name, methods in stats.items():
        for k, r in methods.items():
            print(name, k, [round(r[f], 2) for f in (*FIELDS[:9], "access_two")])


if __name__ == "__main__":
    main()
