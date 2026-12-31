"""Reserve a new mixed N/S and negative replication cohort for the recurrence guard."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import wfdb
from scripts.lrc_data import (
    history as earlier,
    selection as lrc,
    SUMS,
    fetch,
    relative,
    download,
    prepare,
    count_cycles,
)
from src.research import save

FILE = Path("configs/ace-repeat.json")


def history():
    from scripts.ace_data import selection as initial

    return earlier() | lrc()["records"] | initial()["records"]


def selection():
    return json.loads(FILE.read_text())


def rank(counts):
    arms = {}
    for arm, field, size in (
        ("cycles", "cycles", 40),
        ("frequent", "S", 16),
        ("negative", "cycles", 24),
    ):
        pool = [
            k
            for k, r in counts.items()
            if k not in arms and r["N"] >= 100 and bool(r["S"]) == (arm != "negative")
        ]
        keys = sorted(pool, key=lambda k: (-counts[k][field], k))[:size]
        if len(keys) != size:
            raise ValueError("Insufficient eligible patients")
        arms.update(dict.fromkeys(keys, arm))
    return arms


def select():
    hashes = {}
    with fetch("SHA256SUMS.txt", SUMS).open() as stream:
        for line in stream:
            h, name = line.split()
            if name.startswith("p11/"):
                break
            if name.startswith("p10/") and "_s00." in name:
                hashes[name] = h
    prior = history()
    seen = {r["dat"] for r in prior.values()}
    pool = {}
    for i in range(10600, 11000):
        k = f"p{i:05}"
        row = {e: hashes.get(relative(k) + "." + e) for e in ("dat", "hea", "atr")}
        if k not in prior and all(row.values()) and row["dat"] not in seen:
            pool[k] = row
            seen.add(row["dat"])

    def count(k):
        a = fetch(relative(k) + ".atr", pool[k]["atr"])
        return count_cycles(wfdb.rdann(str(a.with_suffix("")), "atr"))

    with ThreadPoolExecutor(14) as io:
        counts = dict(zip(pool, io.map(count, pool), strict=True))
    arms = rank(counts)
    return dict(counts=counts, arms=arms, records={k: pool[k] for k in arms})


if __name__ == "__main__":
    data = selection() if FILE.exists() else select()
    save(FILE, data)
    jobs = {}
    with ThreadPoolExecutor(12) as io, ProcessPoolExecutor(3) as cpu:
        for result in as_completed([io.submit(download, item) for item in data["records"].items()]):
            k = result.result()
            jobs[k] = cpu.submit(prepare, k)
            print(len(jobs), flush=True)
        data["yield"] = {k: jobs[k].result() for k in data["records"]}
    save(FILE, data)
    print("Sparse", sum(v["sparse"] for v in data["yield"].values()))
