"""Recreate paired review sessions for post-review V safeguards. Local scratch only."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import numpy as np

from scripts.rd_report import cohort, simulate, timeline
from scripts.rw_report import frozen
from src.research import RUN
from src.reviewer_drift import guarded_queue
from src.reviewer_weighting import weighted_queue

STREAMS = (17, 18)
FOLLOWUP = 19
BASELINES = ("screened", "symmetric")
CACHE = RUN / "gs-traces"


def sessions(db, stream, lo, hi):
    cfg = frozen()[0]
    budget = cfg["budgets"][db]
    index = list(cfg["budgets"]).index(db)
    return paired(cohort(db), budget, index, stream, lo, hi)


def paired(data, budget, index, stream, lo, hi, *, random_ties=False):
    cfg, limits, rd, rc = frozen()
    rng = np.random.default_rng([cfg["seed"], index, stream])
    ties = np.random.default_rng([cfg["seed"], index, stream, 1]).integers(0, 2**62, size=hi)
    shape = {k: len(y) for k, (_, y) in data[2].items()}
    ids = {k: j for j, k in enumerate(shape)}
    rng.bit_generator.advance(lo * sum(shape.values()) * 3)
    envs = [timeline(name, budget, rd, rc) for name in cfg["scenarios"]]
    # Last dimension contains local record, graph node, first vote, second vote and F acceptance.
    traces = np.full((2, len(envs), hi - lo, budget, 5), -1, dtype=np.int32)
    for j in range(hi - lo):
        uniforms = {k: rng.random((n, 3)) for k, n in shape.items()}
        for s, env in enumerate(envs):
            for m, mode in enumerate(BASELINES):
                cases = []

                def capture(streams, graphs, predict, budget, readers, log):
                    nonlocal cases
                    cases = log
                    if mode == "screened":
                        return guarded_queue(streams, graphs, predict, budget, readers, cases, {}, mode)
                    return weighted_queue(
                        streams,
                        graphs,
                        predict,
                        budget,
                        readers,
                        cases,
                        limits,
                        mode,
                        tie_seed=int(ties[lo + j]) if random_ties else 100000 * index + lo + j,
                    )

                simulate(data, env, mode, uniforms, rc["rule"], set(), queue_factory=capture)
                traces[m, s, j, : len(cases)] = [
                    (ids[c.key], c.node, c.first, -1 if c.second is None else c.second, int(c.accepted))
                    for c in cases
                ]
    return traces


def produce(db, stream, lo, hi):
    path = CACHE / f"{db}-{stream}-{lo}.npz"
    np.savez_compressed(path, traces=sessions(db, stream, lo, hi))
    print(path, flush=True)


def chunks(db):
    draws = frozen()[0]["draws"]
    step = draws // 4 if db == "svdb" else draws
    return [(lo, lo + step) for lo in range(0, draws, step)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--followup", action="store_true", help="Only generate the fresh confirmation stream"
    )
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [
            pool.submit(partial(produce, db, stream, lo, hi))
            for stream in ((FOLLOWUP,) if args.followup else STREAMS)
            for db in frozen()[0]["budgets"]
            for lo, hi in chunks(db)
        ]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
