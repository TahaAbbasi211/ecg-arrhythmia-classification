"""Preselect a disjoint Icentia screen before scoring any recovery decisions."""

from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path
import json
import wfdb
from scripts.mvr_data import selection, historical, fetch, relative, SUMS, download
from scripts.mvr_repeat import cohort, build
from src.research import save

FILE = Path("configs/pim.json")


def prior():
    return {
        **historical(),
        **selection()["records"],
        **selection(True)["records"],
        **cohort()["records"],
    }


def rank(counts):
    # First enrich for both classes, then add V and S extremes in equal numbers.
    chosen = {}
    for c, n in (("both", 160), ("V", 80), ("S", 80)):
        scores = {
            k: min(r.values()) if c == "both" else r[c] for k, r in counts.items() if k not in chosen
        }
        keys = sorted(scores, key=lambda k: (-scores[k], k))[:n]
        if len(keys) != n or not scores[keys[-1]]:
            raise ValueError("Insufficient independent recordings")
        chosen.update(dict.fromkeys(keys, c))
    return chosen


def select():
    hashes = {}
    with fetch("SHA256SUMS.txt", SUMS).open() as stream:
        for line in stream:
            h, name = line.split()
            if name.startswith("p04/"):
                break
            if "_s00." in name:
                hashes[name] = h
    seen = {r["dat"] for r in prior().values()}
    pool = {}
    for i in range(2380, 3420):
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


def manifest():
    return json.loads(FILE.read_text())


if __name__ == "__main__":
    data = manifest() if FILE.exists() else select()
    save(FILE, data)
    jobs = {}
    with ThreadPoolExecutor(6) as io, ProcessPoolExecutor(3) as cpu:
        for k in io.map(download, data["records"].items()):
            jobs[k] = cpu.submit(build, k)
            print(len(jobs), flush=True)
        data["yield"] = {k: j.result() for k, j in jobs.items()}
    save(FILE, data)
    print("Sparse", sum(r["sparse"] for r in data["yield"].values()))
