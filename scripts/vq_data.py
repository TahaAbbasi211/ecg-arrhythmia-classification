"""Reserve unused single-lead patients enriched for V and mixed S/V before scoring."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
import json
import numpy as np
from scipy.ndimage import median_filter
import wfdb
from scripts.regime_repeat import (
    initial,
    selection as repeat,
    history as earlier,
    fetch,
    relative,
    SUMS,
    download,
    prepare,
)
from src.research import save

FILE = Path("configs/vq.json")


def selection():
    return json.loads(FILE.read_text())


def history():
    return earlier() | initial()["records"] | repeat()["records"]


def burden(ann):
    symbols = np.asarray(ann.symbol)
    keep = np.isin(symbols, ["N", "S", "V"])
    rr = np.diff(ann.sample[keep])
    typical = median_filter(rr, size=31, mode="nearest")[:-1] if len(rr) else rr
    pattern = (
        (symbols[keep][1:-1] == "V")
        & (rr[:-1] > 0.48 * typical)
        & (rr[:-1] < 0.85 * typical)
        & (rr[1:] > 1.10 * typical)
    )
    return dict(
        N=ann.symbol.count("N"),
        S=ann.symbol.count("S"),
        V=ann.symbol.count("V"),
        pattern=int(pattern.sum()),
    )


def count(job):
    k, h = job
    file = fetch(relative(k) + ".atr", h)
    return burden(wfdb.rdann(str(file.with_suffix("")), "atr"))


def rank(counts):
    arms = {}
    for name, field, n in (
        ("mixed", "pattern", 64),
        ("ventricular", "pattern", 72),
        ("control", "S", 24),
    ):
        pool = [
            k
            for k, r in counts.items()
            if k not in arms
            and r["N"] >= 100
            and (
                (name == "mixed" and r["S"] and r["V"])
                or (name == "ventricular" and r["V"])
                or (name == "control" and not r["V"] and r["S"])
            )
        ]
        keys = sorted(pool, key=lambda k: (-counts[k][field], -counts[k]["V"], k))[:n]
        if len(keys) != n or not counts[keys[-1]][field]:
            raise ValueError("Insufficient candidates")
        arms.update(dict.fromkeys(keys, name))
    return arms


def select():
    prior = history()
    hashes = {}
    with fetch("SHA256SUMS.txt", SUMS).open() as stream:
        for line in stream:
            if "_s00." in line:
                h, name = line.split()
                hashes[name] = h
    seen = {r["dat"] for r in prior.values()}
    pool = {}
    for i in range(11000):
        k = f"p{i:05}"
        row = {ext: hashes.get(relative(k) + "." + ext) for ext in ("dat", "hea", "atr")}
        if k not in prior and all(row.values()) and row["dat"] not in seen:
            pool[k] = row
            seen.add(row["dat"])
    jobs = [(k, r["atr"]) for k, r in pool.items()]
    counts = {}
    with ProcessPoolExecutor(5) as cpu:
        for k, r in zip(pool, cpu.map(count, jobs, chunksize=12), strict=True):
            counts[k] = r
            if len(counts) % 1000 == 0:
                print("Rank", len(counts), flush=True)
    arms = rank(counts)
    return dict(counts=counts, arms=arms, records={k: pool[k] for k in arms})


if __name__ == "__main__":
    data = selection() if FILE.exists() else select()
    save(FILE, data)
    jobs = {}
    with ThreadPoolExecutor(14) as io, ProcessPoolExecutor(3) as cpu:
        for f in as_completed([io.submit(download, item) for item in data["records"].items()]):
            k = f.result()
            jobs[k] = cpu.submit(prepare, k)
            print(len(jobs), flush=True)
        data["yield"] = {k: j.result() for k, j in jobs.items()}
    save(FILE, data)
    print("Sparse", sum(r["sparse"] for r in data["yield"].values()))
