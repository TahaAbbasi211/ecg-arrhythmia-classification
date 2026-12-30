"""New Icentia s00 screen for multiscale rescue. Never score during selection."""

from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path
import json
import wfdb
from scripts.mvr_data import relative, fetch, SUMS, download
from scripts.mvr_repeat import build
from scripts.pim_data import manifest, prior
from scripts.pim_confirm import cohort
from src.research import save

FILE = Path("configs/msv.json")


def previous():
    return {**prior(), **manifest()["records"], **cohort()["records"]}


def selection():
    return json.loads(FILE.read_text())


def rank(counts):
    arms = {}
    for c, n in (("V", 90), ("S", 60), ("both", 50)):
        scores = {
            k: (min(row.values()) if c == "both" else row[c])
            for k, row in counts.items()
            if k not in arms
        }
        keys = sorted(scores, key=lambda k: (-scores[k], k))[:n]
        if len(keys) != n or not scores[keys[-1]]:
            raise ValueError("Insufficient independent recordings")
        arms.update(dict.fromkeys(keys, c))
    return arms


def select():
    hashes = {}
    with fetch("SHA256SUMS.txt", SUMS).open() as stream:
        for line in stream:
            h, name = line.split()
            if name.startswith("p05/"):
                break
            if "_s00." in name:
                hashes[name] = h
    seen = {r["dat"] for r in previous().values()}
    pool = {}
    for i in range(3820, 4640):
        k = f"p{i:05}"
        row = {e: hashes.get(relative(k) + "." + e) for e in ("dat", "hea", "atr")}
        if all(row.values()) and row["dat"] not in seen:
            pool[k] = row
            seen.add(row["dat"])

    def count(k):
        a = fetch(relative(k) + ".atr", pool[k]["atr"])
        symbols = wfdb.rdann(str(a.with_suffix("")), "atr").symbol
        return {s: symbols.count(s) for s in ("S", "V")}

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
            jobs[k] = cpu.submit(build, k)
            print(len(jobs), flush=True)
        data["yield"] = {k: j.result() for k, j in jobs.items()}
    save(FILE, data)
    print("Sparse", sum(r["sparse"] for r in data["yield"].values()))
