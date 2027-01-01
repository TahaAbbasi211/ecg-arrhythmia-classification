"""Prepare frozen NCV grids for the reserved sample without using CLD outputs."""

import json
from scripts.cld_reserve import FILE, pool
from scripts.cld_data import development
from scripts.cld_cache import prepare
from scripts.cld_train import sources
from scripts.ncv_train import read


def split():
    dev = development()
    cfg = read("cld-frozen")
    if cfg["sources"] != sources():
        raise ValueError("Frozen experiment changed")
    available, seen = pool()
    data = json.loads(FILE.read_text())
    records = data["records"]
    hashes = {r["hashes"]["dat"] for r in records.values()}
    donors = set().union(*(b["owners"] for b in cfg["bank"].values()))
    if (
        len(records) != 36
        or len(hashes - seen) != len(records)
        or not set(records) <= set(available)
        or set(records) & (set(dev) | donors)
        or records.keys() != data["screen"].keys()
        or any(r["segment"].split("/")[1] != k for k, r in records.items())
    ):
        raise ValueError("Patient or signal overlap")
    return dev, {k: r for k, r in records.items() if not data["screen"][k]["sparse"]}


if __name__ == "__main__":
    prepare(split()[1])
