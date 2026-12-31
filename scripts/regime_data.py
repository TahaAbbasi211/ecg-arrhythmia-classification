"""Reserve independent mixed s00 records before studying episode-level corrections."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
import json
import numpy as np
from scipy.ndimage import median_filter
import wfdb
from scripts.hvr_data import (
    history as previous,
    selection as earlier,
    SUMS,
    fetch,
    relative,
    download,
    prepare,
)
from src.research import save

FILE = Path("configs/regime.json")


def history():
    return previous() | earlier()["records"]


def selection():
    return json.loads(FILE.read_text())


def count(item):
    k, checksum = item
    file = fetch(relative(k) + ".atr", checksum)
    ann = wfdb.rdann(str(file.with_suffix("")), "atr")
    mask = np.isin(ann.symbol, ["N", "S", "V"])
    rr = np.diff(ann.sample[mask])
    typical = median_filter(rr, size=31, mode="nearest")
    normal = np.asarray(ann.symbol)[mask][1:-1] == "N"
    early = (
        normal
        & (rr[:-1] > 0.40 * typical[:-1])
        & (rr[:-1] < 0.82 * typical[:-1])
        & (rr[1:] > 0.90 * typical[:-1])
    )
    return int(early.sum())


def rank(counts):
    arms = {}
    for name, n in (("early", 88), ("irregular", 48), ("S", 32)):
        pool = [k for k, v in counts.items() if k not in arms and v["S"] > 0 and v["N"] >= 100]
        keys = sorted(pool, key=lambda k: (-counts[k][name], -counts[k]["S"], k))[:n]
        if len(keys) != n:
            raise ValueError("Insufficient mixed records")
        arms.update(dict.fromkeys(keys, name))
    return arms


def select():
    prior = history()
    counts = {
        k: r for k, r in earlier()["counts"].items() if k not in prior and r["N"] >= 100 and r["S"] > 0
    }
    hashes = {}
    with fetch("SHA256SUMS.txt", SUMS).open() as stream:
        for line in stream:
            if "_s00." in line:
                h, name = line.split()
                hashes[name] = h
    jobs = [(k, hashes[relative(k) + ".atr"]) for k in counts]
    with ProcessPoolExecutor(5) as pool:
        for i, (k, value) in enumerate(zip(counts, pool.map(count, jobs, chunksize=8), strict=True), 1):
            counts[k]["early"] = value
            if i % 500 == 0:
                print("Rank", i, flush=True)
    arms = rank(counts)
    records = {k: {e: hashes[relative(k) + "." + e] for e in ("dat", "hea", "atr")} for k in arms}
    seen = {r["dat"] for r in prior.values()}
    if len({r["dat"] for r in records.values()} - seen) != len(records):
        raise ValueError("Repeated waveform")
    return dict(counts=counts, arms=arms, records=records)


if __name__ == "__main__":
    data = selection() if FILE.exists() else select()
    save(FILE, data)
    jobs = {}
    with ThreadPoolExecutor(14) as io, ProcessPoolExecutor(3) as cpu:
        for f in as_completed([io.submit(download, item) for item in data["records"].items()]):
            k = f.result()
            jobs[k] = cpu.submit(prepare, k)
            print(len(jobs), flush=True)
        data["yield"] = {k: jobs[k].result() for k in data["records"]}
    save(FILE, data)
    print("Sparse", sum(r["sparse"] for r in data["yield"].values()))
