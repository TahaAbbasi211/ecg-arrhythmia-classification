"""Replay class guards during simulated temporal changes in reviewer quality."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
from scripts.cr_noise import reply
from scripts.cr_report import Cache, frozen, inputs
from scripts.dro_report import read
from scripts.rc_report import panel, predictor, settings
from scripts.rd_freeze import protocol
from scripts.verify_assets import digest
from scripts.vft_metrics import summary
from src.research import REPORT, save
from src.reviewer_consensus import route, stratum
from src.reviewer_drift import EXPLORATORY, guarded_queue

FIELDS = (
    "reads",
    "second",
    "true_f",
    "false_f",
    "patients",
    "harm_n",
    "harm_s",
    "harm_v",
    "access_two",
    "lost",
    "gained",
    "alarm_a",
    "alarm_b",
    "early_a",
    "post_a",
    "delay_sum",
    "v_split_added",
    "primary_b",
)


@lru_cache(maxsize=1)
def setup():
    cfg = read("rd-frozen")
    if cfg != protocol() or read("rc-summary")["frozen"] != cfg["prior"]:
        raise ValueError("Changed reviewer protocol")
    cfg["modes"].extend(EXPLORATORY)
    cfg["scenarios"]["mirror"] = ["moderate", "fatigue_b", 0.35, False]
    return cfg, settings(), frozen()[:3]


@lru_cache(maxsize=2)
def cohort(db):
    _, parent, (cr, cb, sources) = setup()
    records, before = inputs(db, sources)
    cache = Cache({k: g for k, (g, _) in records.items()}, cb, cr)
    return cache, predictor(cache, parent["model"]), records, before.sum(0)


def timeline(name, budget, cfg, parent):
    """Simulation ground truth is indexed by number of readings already consumed."""
    start, end, fraction, gradual = cfg["scenarios"][name]
    readers, initial = panel(parent["scenarios"][start], parent)
    if end in ("fatigue", "fatigue_b"):
        affected = "A" if end == "fatigue" else "B"
        final = {k: cfg["fatigue_a"] if k[1] == affected else v for k, v in initial.items()}
    else:
        final = panel(parent["scenarios"][end], parent)[1]
    change = int(fraction * budget) if start != end else budget
    rates = []
    for i in range(budget):
        if i < change:
            rates.append(initial)
        elif not gradual:
            rates.append(final)
        else:
            t = (i - change + 1) / (budget - change)
            rates.append(
                {
                    k: tuple(x + t * (y - x) for x, y in zip(v, final[k], strict=True))
                    for k, v in initial.items()
                }
            )
    return readers, rates, change


def simulate(data, env, policy, u, rule, reference, *, queue_factory=None):
    cache, predict, records, before = data
    readers, rates, change = env
    budget = len(rates)
    cases, monitors = [], {}
    selector = "conservative" if policy == "conservative" else "redundant"
    streams = {k: cache.stream(k, selector) for k in records}
    if queue_factory is not None:
        queue = queue_factory(streams, cache.graphs, predict, budget, readers, cases)
    elif policy in ("conservative", "residual2"):
        queue = route(
            streams,
            cache.graphs,
            predict,
            budget,
            readers,
            rule,
            cases,
            "single" if policy == "conservative" else policy,
        )
    else:
        queue = guarded_queue(streams, cache.graphs, predict, budget, readers, cases, monitors, policy)
    entry = next(queue, None)
    reads = 0
    while entry is not None:
        c, r, stage = entry
        i = c.node
        g, y = records[c.key]
        base = int(g["base"][i])
        errors = rates[reads][stratum(base), r]
        a, b, w = u[c.key][i]
        value = reply(int(y[i]), a if stage == 1 else b, errors, base)
        if stage == 2 and w < errors[2]:
            value = c.first
        reads += 1
        try:
            entry = queue.send(value)
        except StopIteration:
            break

    delta = np.zeros_like(before)
    hits = set()
    cost = dict.fromkeys(records, 0)
    split = seconds = assigned = 0
    for c in cases:
        k, i = c.key, c.node
        cost[k] += 1
        assigned += int(c.reader == "B")
        seconds += int(c.second is not None)
        if not c.accepted:
            continue
        g, y = records[k]
        base, true = int(g["base"][i]), int(y[i])
        if true == 4 or 3 not in (c.first, c.second) or base not in (0, 2, 4, 6):
            raise ValueError("Invalid F change")
        if base == 2 and c.second is not None and c.first != c.second:
            split += 1
        if true == 3:
            hits.add(k)
        delta[true, base] -= 1
        delta[true, 3] += 1
    if reads != len(cases) + seconds or reads > budget or np.any(before + delta < 0):
        raise ValueError("Invalid reading or event accounting")
    if split and policy not in ("residual2", "supported"):
        raise ValueError("V changed on disagreement")
    if policy == "residual2":
        reference = hits
    alarm = {k: m.alarm_at for k, m in monitors.items() if m.alarm_at is not None}
    a = alarm.get("A", 0)
    tp = delta[3, 3]
    row = [
        reads,
        seconds,
        tp,
        delta[:, 3].sum() - tp,
        len(hits),
        *-np.diag(delta)[:3],
        sum(n >= 2 for n in cost.values()),
        len(reference - hits),
        len(hits - reference),
        int(bool(a)),
        int("B" in alarm),
        int(0 < a <= change),
        int(a > change),
        max(0, a - change),
        split,
        assigned,
    ]
    return np.array(row), delta, hits


def comparison(cfg):
    return dict(
        cfg, modes=["residual2", "matched", "balanced", "screened"], repeat=list(cfg["scenarios"])
    )


def block(task):
    db, repeat, lo, hi = task
    cfg, parent, _ = setup()
    if repeat == "comparison":
        cfg = comparison(cfg)
    data = cohort(db)
    budget = cfg["budgets"][db]
    names = cfg["repeat"] if repeat else cfg["scenarios"]
    envs = {k: timeline(k, budget, cfg, parent) for k in names}
    stream = {False: 9, True: 11, "fresh": 12, "comparison": 13}[repeat]
    rng = np.random.default_rng([cfg["seed"], list(cfg["budgets"]).index(db), stream])
    shape = {k: len(y) for k, (_, y) in data[2].items()}
    rng.bit_generator.advance(lo * sum(shape.values()) * 3)
    output = np.zeros((len(names), len(cfg["modes"]), hi - lo, len(FIELDS)), int)
    changes = np.zeros((*output.shape[:2], *data[3].shape), int)
    for j in range(hi - lo):
        uniforms = {k: rng.random((n, 3)) for k, n in shape.items()}
        for s, (name, env) in enumerate(envs.items()):
            if name == "perfect" and j:
                output[s, :, j] = output[s, :, 0]
                continue
            reference = set()
            for m, mode in enumerate(cfg["modes"]):
                v, delta, hits = simulate(data, env, mode, uniforms, parent["rule"], reference)
                if mode == "residual2":
                    reference = hits
                output[s, m, j] = v
                changes[s, m] += delta * ((hi - lo) if name == "perfect" else 1)
    print(db, repeat, lo, hi, flush=True)
    return output, changes, data[3]


def summarize(result, changes, before, names, cfg, combined=False):
    nr = result.shape[2]
    stats = {}
    for i, name in enumerate(names):
        stats[name] = {}
        for j, mode in enumerate(cfg["modes"]):
            a = result[i, j]
            means = dict(zip(FIELDS, a.mean(0).tolist(), strict=True))
            if mode == "conservative":
                del means["lost"], means["gained"]
            if combined:
                cm = before * nr + changes[i, j]
                scores = summary(cm)
                means["pooled"] = {
                    c: {f: scores[c][f] for f in ("precision", "recall", "f1")} for c in "NSVF"
                }
                for other in ("residual2", "conservative", "rotate", "matched"):
                    if mode == other or other not in cfg["modes"]:
                        continue
                    d = a - result[i, cfg["modes"].index(other)]
                    means["vs_" + other] = {
                        FIELDS[k]: dict(
                            mean=float(d[:, k].mean()),
                            mcse=float(d[:, k].std(ddof=1) / np.sqrt(nr)),
                            interval=np.percentile(d[:, k], [2.5, 97.5]).tolist(),
                        )
                        for k in (2, 3, 4, 7)
                    }
            stats[name][mode] = means
    return stats


def combine(pool, cfg, repeat):
    dbs = list(cfg["budgets"])
    names = cfg["repeat"] if repeat else cfg["scenarios"]
    draws = cfg["repeat_draws" if repeat else "draws"]
    by_db = {}
    for db in dbs:
        size = draws // 4 if db == "svdb" else draws
        by_db[db] = [pool.submit(block, (db, repeat, j, j + size)) for j in range(0, draws, size)]
    return by_db, names


def collect(plan, cfg, repeat):
    by_db, names = plan
    cohorts = {}
    total = changes = cm = 0
    old = read("rc-summary")
    for db, jobs in by_db.items():
        parts = [j.result() for j in jobs]
        rows = np.concatenate([p[0] for p in parts], axis=2)
        delta = sum(p[1] for p in parts)
        before = parts[0][2]
        cohorts[db] = summarize(rows, delta, before, names, cfg)
        if not repeat:
            for name in ("perfect", "moderate", "correlated"):
                for policy, original in (("conservative", "baseline"), ("residual2", "residual2")):
                    for key in FIELDS[:9]:
                        if cohorts[db][name][policy][key] != old["cohorts"][db][name][original][key]:
                            raise ValueError(f"{db} {name} {policy} drift in {key}")
        total += rows
        changes += delta
        cm += before
    return dict(cohorts=cohorts, all=summarize(total, changes, cm, names, cfg, True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--write", action="store_true")
    parser.add_argument(
        "--comparison",
        action="store_true",
        help="Extra independent draws with matched rotation thresholds",
    )
    args = parser.parse_args()
    cfg = setup()[0]
    if args.comparison:
        cfg = comparison(cfg)
        parts = {"comparison": "comparison"}
        filename = "rd-comparison"
    else:
        parts = {"primary": False, "repeat": True, "fresh": "fresh"}
        filename = "rd-summary"
    result = dict(frozen=digest(REPORT / "rd-frozen.json"))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {p: combine(pool, cfg, r) for p, r in parts.items()}
        for p, r in parts.items():
            result[p] = collect(jobs[p], cfg, r)
    if args.write:
        save(REPORT / (filename + ".json"), result)
    if read(filename) != result:
        raise ValueError("Drift replay mismatch")
    for part in parts:
        for name, methods in result[part]["all"].items():
            for mode, r in methods.items():
                print(part, name, mode, [round(r[k], 3) for k in (*FIELDS[:9], "alarm_a", "post_a")])


if __name__ == "__main__":
    main()
