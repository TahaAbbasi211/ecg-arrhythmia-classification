"""Additional mixed N/S screen enriched for recurrent short-long cycles."""

import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
import numpy as np
from scipy.ndimage import median_filter
import wfdb
from scripts.arm_data import used, manifest, relative, fetch, SUMS, download, prepare
from src.research import save

FILE = Path("configs/arm-repeat.json")


def selection():
    return json.loads(FILE.read_text())


def count_cycles(ann):
    symbols = np.asarray(ann.symbol)
    beats = np.isin(symbols, ["N", "S", "V"])
    rr = np.diff(ann.sample[beats]).astype(float)
    cycles = 0
    if len(rr) >= 25:
        typical = median_filter(rr, size=25, mode="nearest")[:-1]
        cycles = int(
            np.count_nonzero(
                (symbols[beats][1:-1] == "N")
                & (rr[:-1] > 0.55 * typical)
                & (rr[:-1] < 0.8 * typical)
                & (rr[1:] > typical)
                & (rr[1:] < 1.4 * typical)
            )
        )
    return dict(N=int((symbols == "N").sum()), S=int((symbols == "S").sum()), cycles=cycles)


def rank(counts):
    pool = [k for k, v in counts.items() if v["N"] >= 100 and v["S"] > 0]
    order = sorted(pool, key=lambda k: (-counts[k]["cycles"], k))
    if len(order) < 60:
        raise ValueError("Insufficient mixed recordings")
    return order[:60]


def select():
    hashes = {}
    with fetch("SHA256SUMS.txt", SUMS).open() as stream:
        for line in stream:
            h, name = line.split()
            if name.startswith("p09/"):
                break
            if name.startswith("p08/") and "_s00." in name:
                hashes[name] = h
    prior = used() | manifest()["records"]
    seen = {r["dat"] for r in prior.values()}
    pool = {}
    for i in range(8000, 8600):
        k = f"p{i:05}"
        row = {e: hashes.get(relative(k) + "." + e) for e in ("dat", "hea", "atr")}
        if k not in prior and all(row.values()) and row["dat"] not in seen:
            pool[k] = row
            seen.add(row["dat"])

    def count(k):
        a = fetch(relative(k) + ".atr", pool[k]["atr"])
        return count_cycles(wfdb.rdann(str(a.with_suffix("")), "atr"))

    with ThreadPoolExecutor(12) as io:
        counts = dict(zip(pool, io.map(count, pool), strict=True))
    return dict(counts=counts, records={k: pool[k] for k in rank(counts)})


if __name__ == "__main__":
    data = selection() if FILE.exists() else select()
    save(FILE, data)
    jobs = {}
    with ThreadPoolExecutor(10) as io, ProcessPoolExecutor(2) as cpu:
        for result in as_completed([io.submit(download, item) for item in data["records"].items()]):
            k = result.result()
            jobs[k] = cpu.submit(prepare, k)
            print(len(jobs), flush=True)
        data["yield"] = {k: jobs[k].result() for k in data["records"]}
    save(FILE, data)
    print("Sparse", sum(v["sparse"] for v in data["yield"].values()))
