"""Confirm a locked S timing veto on additional S-enriched detector failures."""

from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path
import json
import wfdb
from scripts.mvr_data import relative, fetch, SUMS, download
from scripts.mvr_repeat import build
from scripts.pim_data import manifest, prior
from src.research import save

FILE = Path("configs/pim-confirm.json")


def cohort():
    return json.loads(FILE.read_text())


def rank(counts):
    return sorted(counts, key=lambda k: (-counts[k], k))[:96]


def select():
    hashes = {}
    with fetch("SHA256SUMS.txt", SUMS).open() as stream:
        for line in stream:
            h, name = line.split()
            if name.startswith("p04/"):
                break
            if "_s00." in name:
                hashes[name] = h
    seen = {r["dat"] for r in [*prior().values(), *manifest()["records"].values()]}
    pool = {}
    for i in range(3420, 3820):
        k = f"p{i:05}"
        row = {e: hashes.get(relative(k) + "." + e) for e in ("dat", "hea", "atr")}
        if all(row.values()) and row["dat"] not in seen:
            pool[k] = row
            seen.add(row["dat"])

    def count(k):
        a = fetch(relative(k) + ".atr", pool[k]["atr"])
        return wfdb.rdann(str(a.with_suffix("")), "atr").symbol.count("S")

    with ThreadPoolExecutor(8) as io:
        counts = dict(zip(pool, io.map(count, pool), strict=True))
    return dict(counts=counts, records={k: pool[k] for k in rank(counts)})


if __name__ == "__main__":
    data = cohort() if FILE.exists() else select()
    save(FILE, data)
    jobs = {}
    with ThreadPoolExecutor(8) as io, ProcessPoolExecutor(3) as cpu:
        for k in io.map(download, data["records"].items()):
            jobs[k] = cpu.submit(build, k)
            print(len(jobs), flush=True)
        data["yield"] = {k: j.result() for k, j in jobs.items()}
    save(FILE, data)
    print("Sparse", sum(r["sparse"] for r in data["yield"].values()))
