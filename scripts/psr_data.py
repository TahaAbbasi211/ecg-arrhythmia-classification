"""Screen high-S and S-negative segments before applying the fixed sparse gate."""

from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path
import json
import wfdb
from scripts.mvr_data import relative, fetch, SUMS, download
from scripts.msv_joint import prior, joint
from scripts.msv_repeat import prepare
from src.research import save

FILE = Path("configs/psr.json")


def selection():
    return json.loads(FILE.read_text())


def previous():
    return {**prior(), **joint()["records"]}


def rank(counts):
    arms = {}
    for positive, n, c in ((True, 90, "S"), (False, 54, "N")):
        eligible = [k for k in counts if bool(counts[k]["S"]) == positive and counts[k][c] > 0]
        keys = sorted(eligible, key=lambda k: (-counts[k][c], k))[:n]
        if len(keys) != n:
            raise ValueError("Insufficient independent recordings")
        arms.update(dict.fromkeys(keys, c))
    return arms


def select():
    hashes = {}
    with fetch("SHA256SUMS.txt", SUMS).open() as stream:
        for line in stream:
            h, name = line.split()
            if name.startswith("p06/"):
                break
            if "_s00." in name:
                hashes[name] = h
    seen = {r["dat"] for r in previous().values()}
    pool = {}
    for i in range(5000, 5540):
        k = f"p{i:05}"
        row = {e: hashes.get(relative(k) + "." + e) for e in ("dat", "hea", "atr")}
        if all(row.values()) and row["dat"] not in seen:
            pool[k] = row
            seen.add(row["dat"])

    def count(k):
        a = fetch(relative(k) + ".atr", pool[k]["atr"])
        symbols = wfdb.rdann(str(a.with_suffix("")), "atr").symbol
        return {s: symbols.count(s) for s in ("S", "V", "N")}

    with ThreadPoolExecutor(8) as io:
        counts = dict(zip(pool, io.map(count, pool), strict=True))
    arms = rank(counts)
    return dict(counts=counts, arms=arms, records={k: pool[k] for k in arms})


if __name__ == "__main__":
    data = selection() if FILE.exists() else select()
    save(FILE, data)
    jobs = {}
    with ThreadPoolExecutor(8) as io, ProcessPoolExecutor(3) as cpu:
        for k in io.map(download, data["records"].items()):
            jobs[k] = cpu.submit(prepare, k)
            print(len(jobs), flush=True)
        data["yield"] = {k: j.result() for k, j in jobs.items()}
    save(FILE, data)
    print("Sparse", sum(r["sparse"] for r in data["yield"].values()))
