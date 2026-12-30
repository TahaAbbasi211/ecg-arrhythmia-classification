"""Replicate the same policy on a new early-N screen without revising the gates."""

from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import wfdb
from scripts.acp_data import selection as first, previous as initial, burden
from scripts.acp_cache import build
from scripts.mvr_data import relative, fetch, SUMS, download
from scripts.lpr_repeat import prepare as baseline
from src.research import save

FILE = Path("configs/acp-repeat.json")


def selection():
    return json.loads(FILE.read_text())


def previous():
    return initial() | first()["records"]


def prepare(k):
    row = baseline(k)
    if row["sparse"]:
        build(k)
    return row


def rank(counts):
    arms = {}
    for name, positive, n in (("negative", False, 40), ("mixed", True, 24)):
        pool = [k for k, v in counts.items() if bool(v["S"]) == positive]
        keys = sorted(pool, key=lambda k: (-counts[k]["early"], k))[:n]
        if len(keys) != n:
            raise ValueError("Insufficient independent recordings")
        arms.update(dict.fromkeys(keys, name))
    return arms


def select():
    hashes = {}
    with fetch("SHA256SUMS.txt", SUMS).open() as stream:
        for line in stream:
            h, name = line.split()
            if name.startswith("p07/"):
                break
            if name.startswith(("p05/", "p06/")) and "_s00." in name:
                hashes[name] = h
    used = previous()
    seen = {r["dat"] for r in used.values()}
    pool = {}
    for i in range(6600, 7000):
        k = f"p{i:05}"
        if k in used:
            continue
        row = {e: hashes.get(relative(k) + "." + e) for e in ("dat", "hea", "atr")}
        if all(row.values()) and row["dat"] not in seen:
            pool[k] = row
            seen.add(row["dat"])

    def count(k):
        a = fetch(relative(k) + ".atr", pool[k]["atr"])
        return burden(wfdb.rdann(str(a.with_suffix("")), "atr"))

    with ThreadPoolExecutor(14) as io:
        counts = dict(zip(pool, io.map(count, pool), strict=True))
    arms = rank(counts)
    return dict(counts=counts, arms=arms, records={k: pool[k] for k in arms})


if __name__ == "__main__":
    data = selection() if FILE.exists() else select()
    save(FILE, data)
    jobs = {}
    with ThreadPoolExecutor(14) as io, ProcessPoolExecutor(3) as cpu:
        for result in as_completed([io.submit(download, item) for item in data["records"].items()]):
            k = result.result()
            jobs[k] = cpu.submit(prepare, k)
            print(len(jobs), flush=True)
        data["yield"] = {k: jobs[k].result() for k in data["records"]}
    save(FILE, data)
    print("Sparse", sum(r["sparse"] for r in data["yield"].values()))
