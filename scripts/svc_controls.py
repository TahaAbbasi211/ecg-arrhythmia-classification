"""Run the frozen predecessors and cluster extraction for independent controls."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from scripts.br_cache import prepare as beat
from scripts.pr_cache import prepare as rhythm
from scripts.qv_cache import incart, keys, prepare as qrs
from scripts.qv_temporal import Window, CLUSTERS, generate
from scripts.svc_cache import prepare
from src.datasets import acquire, spec


def layers(item):
    qrs(item)
    beat(item)
    rhythm(item)
    prepare(item)


def batch(ids):
    cfg = spec("incartdb")
    window = Window("incartdb", Path(cfg["path"]), Path("configs/incartdb.json"), 0, 1800 * cfg["fs"])
    generate(ids, window, incart)
    for k in ids:
        layers((window.name, k))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("db", choices=["incartdb", CLUSTERS.name])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    ids = keys(args.db)
    n = args.workers
    with ProcessPoolExecutor(n) as pool:
        if args.db == "incartdb":
            acquire("incartdb", offline=True)
            list(pool.map(batch, [ids[i::n] for i in range(n)]))
        else:
            list(pool.map(layers, [(args.db, k) for k in ids]))
