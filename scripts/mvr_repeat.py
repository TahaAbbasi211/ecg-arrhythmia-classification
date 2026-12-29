"""Additional blind challenge enriched for both S and V in the same recording."""

from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
import wfdb
from threadpoolctl import threadpool_limits
from scripts.mvr_data import (
    selection,
    historical,
    fetch,
    relative,
    SUMS,
    extract,
    gridfile,
    load,
    download,
)
from scripts.mvr_cache import cache, settings
from src.mvr import prepare
from src.research import save

FILE = Path("configs/mvr-repeat.json")


def cohort():
    return json.loads(FILE.read_text())


def rank(counts):
    return sorted(counts, key=lambda k: (-min(counts[k].values()), k))[:80]


def select():
    hashes = {}
    with fetch("SHA256SUMS.txt", SUMS).open() as stream:
        for line in stream:
            h, name = line.split()
            if name.startswith("p03/"):
                break
            if "_s00." in name:
                hashes[name] = h
    prior = {**historical(), **selection()["records"], **selection(True)["records"]}
    seen = {r["dat"] for r in prior.values()}
    pool = {}
    for i in range(2020, 2380):
        k = f"p{i:05}"
        row = {e: hashes.get(relative(k) + "." + e) for e in ("dat", "hea", "atr")}
        if all(row.values()) and row["dat"] not in seen:
            pool[k] = row
            seen.add(row["dat"])

    def count(k):
        a = fetch(relative(k) + ".atr", pool[k]["atr"])
        symbols = wfdb.rdann(str(a.with_suffix("")), "atr").symbol
        return {s: symbols.count(s) for s in ("S", "V")}

    with ThreadPoolExecutor(6) as io:
        counts = dict(zip(pool, io.map(count, pool), strict=True))
    return dict(counts=counts, records={k: pool[k] for k in rank(counts)})


def build(k):
    row = extract(k)
    if row["sparse"]:
        with threadpool_limits(1), np.load(gridfile(k)) as f:
            a = prepare(*load(k), dict(f), settings())
            np.savez(cache(k), role="repeat", **a)
    return row


if __name__ == "__main__":
    data = cohort() if FILE.exists() else select()
    save(FILE, data)
    jobs = {}
    with ThreadPoolExecutor(6) as io, ProcessPoolExecutor(3) as cpu:
        for k in io.map(download, data["records"].items()):
            jobs[k] = cpu.submit(build, k)
            print(k, flush=True)
        data["yield"] = {k: j.result() for k, j in jobs.items()}
    save(FILE, data)
    print([k for k, r in data["yield"].items() if r["sparse"]])
