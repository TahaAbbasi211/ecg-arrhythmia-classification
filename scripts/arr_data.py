"""Preselect a new Icentia s00 challenge by annotation burden and raw detector yield."""

from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path
import json
import wfdb
from scripts.cpa_data import SUMS, fetch, relative
from scripts.cpa_quality import centers
from scripts.rsn_report import groups
from scripts.rsn_baseline import load
from src.research import save

FILE = Path("configs/arr.json")


def previous():
    return {k: r.get("hashes", r) for cohort in groups().values() for k, r in cohort.items()}


def manifest():
    return json.loads(FILE.read_text())


def select():
    hashes = {}
    with fetch("SHA256SUMS.txt", SUMS).open() as stream:
        for line in stream:
            h, name = line.split()
            if name.startswith("p02/"):
                break
            if "_s00." in name:
                hashes[name] = h
    seen = {r["dat"] for r in previous().values()}
    pool = {}
    for i in range(740, 1220):
        k = f"p{i:05}"
        row = {e: hashes.get(relative(k) + "." + e) for e in ("dat", "hea", "atr")}
        if all(row.values()) and row["dat"] not in seen:
            pool[k] = row
            seen.add(row["dat"])

    def count(k):
        a = fetch(relative(k) + ".atr", pool[k]["atr"])
        return wfdb.rdann(str(a.with_suffix("")), "atr").symbol.count("S")

    with ThreadPoolExecutor(6) as io:
        counts = dict(zip(pool, io.map(count, pool), strict=True))
    keys = sorted(counts, key=lambda k: (-counts[k], k))[:120]
    if len(keys) != 120 or not counts[keys[-1]]:
        raise ValueError("Insufficient independent records")
    return dict(counts=counts, records={k: pool[k] for k in keys})


def download(item):
    k, hashes = item
    for ext, h in hashes.items():
        fetch(relative(k) + "." + ext, h)
    return k


def check(k):
    x, fs = load(k)
    n = len(centers(x, fs))
    return dict(samples=len(x), fs=int(fs), raw=n, sparse=bool(n * 60 * fs < len(x) * 10))


if __name__ == "__main__":
    data = manifest() if FILE.exists() else select()
    save(FILE, data)
    jobs = {}
    with ThreadPoolExecutor(6) as io, ProcessPoolExecutor(2) as cpu:
        for k in io.map(download, data["records"].items()):
            jobs[k] = cpu.submit(check, k)
            print(k, flush=True)
        data["yield"] = {k: j.result() for k, j in jobs.items()}
    save(FILE, data)
    print([k for k, r in data["yield"].items() if r["sparse"]])
