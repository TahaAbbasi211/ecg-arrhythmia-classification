"""Reproduce the two offline beat layers on the AF replication hour."""

from concurrent.futures import ProcessPoolExecutor
from scripts.br_cache import prepare as beat
from scripts.pr_cache import prepare
from scripts.qv_cache import keys
from scripts.qv_temporal import REPLICATION


def batch(key):
    item = (REPLICATION.name, key)
    beat(item)
    prepare(item)


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(batch, keys(REPLICATION.name)))
