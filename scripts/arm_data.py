"""Select new mixed N/S participants before measuring rescue outcomes."""

from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from pathlib import Path
import json
import wfdb
from scripts.acp_repeat import previous, selection, first, burden, prepare
from scripts.mvr_data import relative, fetch, SUMS, download
from src.research import save

FILE = Path("configs/arm.json")


def manifest():
    return json.loads(FILE.read_text())


def used():
    return previous() | selection()["records"]


def rank(counts):
    arms = {}
    for name, field in (("early", "early"), ("frequent", "S")):
        pool = [k for k, v in counts.items() if k not in arms and v["N"] >= 100 and v["S"]]
        keys = sorted(pool, key=lambda k: (-counts[k][field], k))[:100]
        if len(keys) != 100:
            raise ValueError("Insufficient mixed recordings")
        arms.update(dict.fromkeys(keys, name))
    return arms


def select():
    hashes = {}
    with fetch("SHA256SUMS.txt", SUMS).open() as stream:
        for line in stream:
            h, name = line.split()
            if name.startswith("p08/"):
                break
            if name.startswith(("p05/", "p06/", "p07/")) and "_s00." in name:
                hashes[name] = h
    prior = used()
    seen = {r["dat"] for r in prior.values()}
    known = first()["counts"] | selection()["counts"]
    pool = {}
    for i in range(5000, 8000):
        k = f"p{i:05}"
        if k in prior or (i < 7000 and not known.get(k, {}).get("S")):
            continue
        row = {e: hashes.get(relative(k) + "." + e) for e in ("dat", "hea", "atr")}
        if all(row.values()) and row["dat"] not in seen:
            pool[k] = row
            seen.add(row["dat"])

    def count(k):
        a = fetch(relative(k) + ".atr", pool[k]["atr"])
        ann = wfdb.rdann(str(a.with_suffix("")), "atr")
        return dict(**burden(ann), N=ann.symbol.count("N"), V=ann.symbol.count("V"))

    with ThreadPoolExecutor(14) as io:
        counts = dict(zip(pool, io.map(count, pool), strict=True))
    arms = rank(counts)
    return dict(counts=counts, arms=arms, records={k: pool[k] for k in arms})


if __name__ == "__main__":
    data = manifest() if FILE.exists() else select()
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
