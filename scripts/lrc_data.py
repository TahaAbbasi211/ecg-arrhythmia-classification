"""Independent mixed N/S segments and separate negative controls for rhythm contrast."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import wfdb
from scripts.arm_data import used, manifest, SUMS, fetch, relative, download, prepare
from scripts.arm_repeat import selection as repeat, count_cycles
from src.research import save

FILE = Path("configs/lrc.json")


def history():
    return used() | manifest()["records"] | repeat()["records"]


def selection():
    return json.loads(FILE.read_text())


def rank(counts):
    arms = {}
    for arm, field, size in (
        ("cycles", "cycles", 72),
        ("frequent", "S", 36),
        ("negative", "cycles", 36),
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
            if name.startswith("p10/"):
                break
            if name.startswith(("p08/", "p09/")) and "_s00." in name:
                hashes[name] = h
    prior = history()
    seen = {r["dat"] for r in prior.values()}
    pool = {}
    for i in range(8600, 9600):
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
