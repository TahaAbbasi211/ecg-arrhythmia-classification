"""Select unused Icentia s00 patients by irregular rhythm burden before inference."""

from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from pathlib import Path
import json
import numpy as np
import wfdb
from scripts.ace_repeat import (
    history as past,
    selection as previous,
    prepare,
    download,
    fetch,
    relative,
    SUMS,
)
from src.research import save

FILE = Path("configs/hvr.json")


def history():
    return past() | previous()["records"]


def selection():
    return json.loads(FILE.read_text())


def burden(ann):
    mask = np.isin(ann.symbol, ["N", "S", "V"])
    rr = np.diff(ann.sample[mask])
    size = len(rr) // 30 * 30
    irregular = 0
    if size:
        blocks = rr[:size].reshape(-1, 30)
        typical = np.median(blocks, axis=1, keepdims=True)
        variable = np.median(abs(blocks - typical), axis=1, keepdims=True) >= 0.12 * typical
        normal = np.asarray(ann.symbol)[mask][1 : size + 1].reshape(-1, 30) == "N"
        irregular = int(
            (normal & variable & (blocks > 0.40 * typical) & (blocks < 0.80 * typical)).sum()
        )
    return dict(N=ann.symbol.count("N"), S=ann.symbol.count("S"), irregular=irregular)


def rank(counts):
    arms = {}
    for name, field, n in (
        ("mixed", "irregular", 72),
        ("negative", "irregular", 64),
        ("frequent", "S", 24),
    ):
        pool = [
            k
            for k, r in counts.items()
            if k not in arms and r["N"] >= 100 and bool(r["S"]) == (name != "negative")
        ]
        keys = sorted(pool, key=lambda k: (-counts[k][field], k))[:n]
        if len(keys) != n:
            raise ValueError("Insufficient eligible patients")
        arms.update(dict.fromkeys(keys, name))
    return arms


def select():
    hashes = {}
    with fetch("SHA256SUMS.txt", SUMS).open() as stream:
        for line in stream:
            if "_s00." in line:
                h, name = line.split()
                hashes[name] = h
    prior = history()
    seen = {r["dat"] for r in prior.values()}
    pool = {}
    for i in range(11000):
        k = f"p{i:05}"
        row = {e: hashes.get(relative(k) + "." + e) for e in ("dat", "hea", "atr")}
        if k not in prior and all(row.values()) and row["dat"] not in seen:
            pool[k] = row
            seen.add(row["dat"])

    def count(k):
        a = fetch(relative(k) + ".atr", pool[k]["atr"])
        return burden(wfdb.rdann(str(a.with_suffix("")), "atr"))

    with ThreadPoolExecutor(6) as io:
        counts = dict(zip(pool, io.map(count, pool), strict=True))
    arms = rank(counts)
    return dict(counts=counts, arms=arms, records={k: pool[k] for k in arms})


if __name__ == "__main__":
    data = selection() if FILE.exists() else select()
    save(FILE, data)
    jobs = {}
    with ThreadPoolExecutor(12) as io, ProcessPoolExecutor(3) as cpu:
        for f in as_completed([io.submit(download, item) for item in data["records"].items()]):
            k = f.result()
            jobs[k] = cpu.submit(prepare, k)
            print(len(jobs), flush=True)
        data["yield"] = {k: jobs[k].result() for k in data["records"]}
    save(FILE, data)
    print("Sparse", sum(v["sparse"] for v in data["yield"].values()))
