"""Independent challenge enriched for early N and for confirmed S annotations."""

from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from pathlib import Path
import json
import numpy as np
from scipy.ndimage import median_filter
import wfdb
from scripts.mvr_data import relative, fetch, SUMS, download
from scripts.lpr_data import previous as historical, selection as first
from scripts.lpr_repeat import cohort, prepare
from src.research import save

FILE = Path("configs/acp.json")


def selection():
    return json.loads(FILE.read_text())


def previous():
    return historical() | first()["records"] | cohort()["records"]


def rank(counts):
    arms = {}
    for name, positive, field, n in (
        ("mixed", True, "early", 64),
        ("negative", False, "early", 64),
        ("high", True, "S", 48),
    ):
        pool = [k for k, v in counts.items() if k not in arms and bool(v["S"]) == positive]
        keys = sorted(pool, key=lambda k: (-counts[k][field], k))[:n]
        if len(keys) != n:
            raise ValueError("Insufficient independent recordings")
        arms.update(dict.fromkeys(keys, name))
    return arms


def burden(ann):
    symbols = np.asarray(ann.symbol)
    mask = np.isin(symbols, ["N", "S", "V"])
    t = ann.sample[mask]
    rr = np.diff(t).astype(float)
    early = 0
    if len(rr) >= 25:
        typical = median_filter(rr, size=25, mode="nearest")
        early = int(
            (
                (symbols[mask][1:-1] == "N")
                & (rr[:-1] < 0.80 * typical[:-1])
                & (rr[:-1] > 0.4 * typical[:-1])
                & (rr[1:] > 0.98 * typical[:-1])
            ).sum()
        )
    return dict(early=early, S=int((symbols == "S").sum()))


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
    for i in range(5000, 6600):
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
