"""Screen high-S, low-S and S-negative segments before applying the fixed sparse gate."""

from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from pathlib import Path
import json
import wfdb
from scripts.mvr_data import relative, fetch, SUMS, download
from scripts.psr_data import previous as historical, selection as first
from scripts.psr_challenge import cohort, process
from src.research import save

FILE = Path("configs/lpr.json")


def selection():
    return json.loads(FILE.read_text())


def previous():
    return {**historical(), **first()["records"], **cohort()["records"]}


def rank(counts):
    ordered = sorted((k for k in counts if counts[k]["S"]), key=lambda k: (-counts[k]["S"], k))
    negative = sorted((k for k in counts if not counts[k]["S"]), key=lambda k: (-counts[k]["V"], k))
    if len(ordered) < 156 or len(negative) < 24:
        raise ValueError("Insufficient independent recordings")
    return (
        dict.fromkeys(ordered[:68], "high")
        | dict.fromkeys(ordered[-88:], "low")
        | dict.fromkeys(negative[:24], "negative")
    )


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
    for i in range(5540, 6000):
        k = f"p{i:05}"
        row = {e: hashes.get(relative(k) + "." + e) for e in ("dat", "hea", "atr")}
        if all(row.values()) and row["dat"] not in seen:
            pool[k] = row
            seen.add(row["dat"])

    def count(k):
        a = fetch(relative(k) + ".atr", pool[k]["atr"])
        symbols = wfdb.rdann(str(a.with_suffix("")), "atr").symbol
        return {s: symbols.count(s) for s in ("S", "V", "N")}

    with ThreadPoolExecutor(10) as io:
        counts = dict(zip(pool, io.map(count, pool), strict=True))
    arms = rank(counts)
    return dict(counts=counts, arms=arms, records={k: pool[k] for k in arms})


if __name__ == "__main__":
    data = selection() if FILE.exists() else select()
    save(FILE, data)
    jobs = {}
    with ThreadPoolExecutor(10) as io, ProcessPoolExecutor(3) as cpu:
        for result in as_completed([io.submit(download, item) for item in data["records"].items()]):
            k = result.result()
            jobs[k] = cpu.submit(process, k)
            print(len(jobs), flush=True)
        data["yield"] = {k: jobs[k].result() for k in data["records"]}
    save(FILE, data)
    print("Sparse", sum(r["sparse"] for r in data["yield"].values()))
