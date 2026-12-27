"""Evaluate role dependence, pooled class metrics and errors under mirrored drift."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial

import numpy as np
from scripts.dro_report import read
from scripts.rd_report import cohort, simulate, timeline, setup, FIELDS
from scripts.rw_freeze import protocol
from scripts.verify_assets import digest
from scripts.vft_metrics import summary
from src.research import REPORT, save
from src.reviewer_weighting import EXPLORATORY, weighted_queue

KEYS = (*FIELDS[:11], "primary_b")
PAIRS = {"abrupt": ["abrupt", "mirror"], "gradual": ["gradual", "gradual_b"]}
CHALLENGE = [15, 16]
SYMMETRY = [17]
TIE_MODES = ["screened", "corroborated", "symmetric"]


@lru_cache(maxsize=1)
def frozen():
    cfg = read("rw-frozen")
    if cfg["protocol"] != protocol():
        raise ValueError("Changed reviewer protocol")
    rd, rc, _ = setup()
    scenarios = dict(rd["scenarios"], gradual_b=["moderate", "fatigue_b", 0.2, True])
    return cfg["protocol"], cfg["development"]["limits"], dict(rd, scenarios=scenarios), rc


def block(task):
    db, stream, lo, hi = task
    cfg, limits, rd, rc = frozen()
    data = cohort(db)
    budget = cfg["budgets"][db]
    names = cfg["scenarios"]
    modes = ["screened", *EXPLORATORY] if stream in CHALLENGE else cfg["modes"]
    if stream in SYMMETRY:
        modes = TIE_MODES
    envs = {k: timeline(k, budget, rd, rc) for k in names}
    rng = np.random.default_rng([cfg["seed"], list(cfg["budgets"]).index(db), stream])
    shape = {k: len(y) for k, (_, y) in data[2].items()}
    rng.bit_generator.advance(lo * sum(shape.values()) * 3)
    output = np.zeros((len(names), len(modes), hi - lo, len(KEYS)), int)
    changes = np.zeros((*output.shape[:2], *data[3].shape), int)
    factories = {m: partial(weighted_queue, limits=limits, mode=m) for m in modes if m != "screened"}
    for j in range(hi - lo):
        uniforms = {k: rng.random((n, 3)) for k, n in shape.items()}
        if stream in SYMMETRY:
            # Same tie sequence in both drift directions, independent of responses.
            seed = 100000 * list(cfg["budgets"]).index(db) + lo + j
            factories["symmetric"] = partial(
                weighted_queue, limits=limits, mode="symmetric", tie_seed=seed
            )
        for s, (name, env) in enumerate(envs.items()):
            if name == "perfect" and j and stream not in SYMMETRY:
                output[s, :, j] = output[s, :, 0]
                continue
            reference = set()
            for m, mode in enumerate(modes):
                row, delta, hits = simulate(
                    data, env, mode, uniforms, rc["rule"], reference, queue_factory=factories.get(mode)
                )
                if mode == "screened":
                    reference = hits
                    row[FIELDS.index("gained")] = 0
                output[s, m, j] = [*row[:11], row[-1]]
                changes[s, m] += delta * (
                    (hi - lo) if name == "perfect" and stream not in SYMMETRY else 1
                )
    print(db, stream, lo, hi, flush=True)
    return output, changes, data[3]


def describe(rows):
    return dict(zip(KEYS, rows.mean(0).tolist(), strict=True))


def differences(diff):
    stats = {}
    for k in (2, 3, 4, 7):
        x = diff[:, k]
        stats[KEYS[k]] = dict(
            mean=float(x.mean()),
            mcse=float(x.std(ddof=1) / np.sqrt(len(x))),
            interval=np.percentile(x, [2.5, 97.5]).tolist(),
        )
    return stats


def summarize(a, changes, before, cfg, combined=False):
    nr = a.shape[2]
    result = {}
    for i, name in enumerate(cfg["scenarios"]):
        methods = {}
        for j, mode in enumerate(cfg["modes"]):
            rows = a[i, j]
            stats = describe(rows)
            scores = summary(before * nr + changes[i, j])
            stats["V"] = scores["V"]["f1"]
            if combined:
                stats["pooled"] = {
                    c: {f: scores[c][f] for f in ("precision", "recall", "f1")} for c in "NSVF"
                }
                stats["mean_abs_imbalance"] = float(
                    np.mean(abs(2 * rows[:, -1] / (rows[:, 0] - rows[:, 1]) - 1))
                )
                if j:
                    stats["vs_screened"] = differences(rows - a[i, 0])
            methods[mode] = stats
        result[name] = methods
    return result


def dependence(a, stats, cfg):
    paired = {}
    for name, pair in PAIRS.items():
        indexes = [cfg["scenarios"].index(k) for k in pair]
        methods = {}
        for j, mode in enumerate(cfg["modes"]):
            left, right = a[indexes, j]
            result = {}
            for k in ("harm_v", "false_f", "true_f", "patients", "V"):
                x, y = [stats[side][mode][k] for side in pair]
                worst = max if k in ("harm_v", "false_f") else min
                result[k] = dict(mean=(x + y) / 2, worst=worst(x, y), gap=abs(x - y))
                if k != "V":
                    idx = KEYS.index(k)
                    result[k]["mean_paired_gap"] = float(np.mean(abs(left[:, idx] - right[:, idx])))
            if j:
                result["vs_screened"] = differences((left + right - a[indexes, 0].sum(0)) / 2)
            methods[mode] = result
        paired[name] = methods
    return paired


def collect(plan, stream, cfg):
    total = changes = cm = 0
    cohorts = {}
    old = read("rd-comparison")["comparison"]["cohorts"]
    for db, jobs in plan.items():
        parts = [job.result() for job in jobs]
        rows = np.concatenate([p[0] for p in parts], axis=2)
        delta = sum(p[1] for p in parts)
        before = parts[0][2]
        cohorts[db] = summarize(rows, delta, before, cfg)
        if stream == 13:
            for name, methods in old[db].items():
                for key in (*KEYS[:9], "primary_b"):
                    if cohorts[db][name]["screened"][key] != methods["screened"][key]:
                        raise ValueError(f"{db} {name} drift in {key}")
        total += rows
        changes += delta
        cm += before
    stats = summarize(total, changes, cm, cfg, True)
    return dict(cohorts=cohorts, all=stats, dependence=dependence(total, stats, cfg))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--write", action="store_true")
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument(
        "--symmetry", action="store_true", help="Compare seeded tie breaking with pseudonym order"
    )
    variants.add_argument(
        "--challenge", action="store_true", help="Run the exploratory pooled allocation on fresh streams"
    )
    args = parser.parse_args()
    cfg = frozen()[0]
    filename = "rw-summary"
    if args.challenge:
        cfg = dict(cfg, streams=CHALLENGE, modes=["screened", *EXPLORATORY])
        filename = "rw-challenge"
    if args.symmetry:
        cfg = dict(cfg, streams=SYMMETRY, modes=TIE_MODES)
        filename = "rw-symmetry"
    result = dict(frozen=digest(REPORT / "rw-frozen.json"))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        plans = {}
        for stream in cfg["streams"]:
            plans[stream] = {}
            for db in cfg["budgets"]:
                size = cfg["draws"] // 4 if db == "svdb" else cfg["draws"]
                plans[stream][db] = [
                    pool.submit(block, (db, stream, j, j + size)) for j in range(0, cfg["draws"], size)
                ]
        for stream, plan in plans.items():
            result[str(stream)] = collect(plan, stream, cfg)
    if args.write:
        save(REPORT / (filename + ".json"), result)
    if read(filename) != result:
        raise ValueError("Weight replay drift")
    for stream in cfg["streams"]:
        for name, methods in result[str(stream)]["all"].items():
            for mode, r in methods.items():
                print(stream, name, mode, [round(r[k], 4) for k in KEYS[:9]])


if __name__ == "__main__":
    main()
