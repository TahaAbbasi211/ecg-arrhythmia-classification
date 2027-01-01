"""Reserve independent patients by aggregate interval counts before scoring."""

import json
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.ndimage import median_filter
import wfdb
from scripts.spv_reserve import (
    FILE as LAST,
    FIRST,
    PREVIOUS,
    baseline,
    check,
    initial,
    prior,
    selection,
    relative,
    fetch,
    SUMS,
)
from src.research import save

FILE = Path("configs/ncv.json")


def count(item):
    k, r = item
    path = fetch(relative(k) + ".atr", r["atr"])
    ann = wfdb.rdann(str(path.with_suffix("")), "atr")
    symbols = np.asarray(ann.symbol)
    use = np.isin(symbols, ["N", "S", "V", "Q"])
    valid = symbols[use]
    rr = np.diff(ann.sample[use])
    normal = median_filter(rr, size=31, mode="nearest")[:-1]
    return int(
        np.sum(
            (valid[1:-1] == "V")
            & (valid[:-2] != "Q")
            & (valid[2:] != "Q")
            & (rr[:-1] < 0.85 * normal)
            & (rr[1:] < 1.12 * normal)
            & (rr[:-1] + rr[1:] < 1.88 * normal)
        )
    )


def reserve():
    used = prior() | selection()["records"]
    for path in (PREVIOUS, FIRST, LAST):
        used.update({k: r["hashes"] for k, r in json.loads(path.read_text())["records"].items()})
    counts = initial()["counts"]
    candidates = {
        k: {}
        for k, r in counts.items()
        if k not in used and r["N"] >= 100 and (r["V"] >= 2 or (not r["V"] and r["S"]))
    }
    index = {relative(k): k for k in candidates}
    with fetch("SHA256SUMS.txt", SUMS).open() as stream:
        for line in stream:
            if "_s00." in line:
                h, name = line.split()
                stem, _, ext = name.rpartition(".")
                if stem in index and ext in ("hea", "atr", "dat"):
                    candidates[index[stem]][ext] = h
    jobs = {k: r for k, r in candidates.items() if counts[k]["V"]}
    with ProcessPoolExecutor(3) as pool:
        burden = dict(zip(jobs, pool.map(count, jobs.items(), chunksize=12), strict=True))
    seen = {r["dat"] for r in used.values()}
    roles = {}
    records = {}
    for role, number in (("mixed", 12), ("ventricular", 28), ("control", 8)):
        pool = [
            k
            for k in candidates
            if (bool(counts[k]["V"]) == (role != "control"))
            and (role == "ventricular" or counts[k]["S"])
        ]

        def rank(k):
            return (-burden.get(k, 0), -counts[k]["V"], -counts[k]["S"], k)

        for k in sorted(pool, key=rank):
            h = candidates[k]
            if h["dat"] in seen:
                continue
            seen.add(h["dat"])
            roles[k] = role
            records[k] = dict(segment=relative(k), hashes=h)
            if list(roles.values()).count(role) == number:
                break
        if list(roles.values()).count(role) != number:
            raise ValueError("Insufficient independent patients")
    return dict(records=records, roles=roles, screening_counts={k: burden.get(k, 0) for k in records})


if __name__ == "__main__":
    data = reserve()
    with ThreadPoolExecutor(6) as pool:
        data["screen"] = dict(pool.map(check, data["records"].items()))
    if FILE.exists() and json.loads(FILE.read_text()) != data:
        raise ValueError("Reservation changed")
    save(FILE, data)
    jobs = [(k, r) for k, r in data["records"].items() if not data["screen"][k]["sparse"]]
    with ProcessPoolExecutor(4) as pool:
        for i, k in enumerate(pool.map(baseline, jobs), 1):
            print(i, k, flush=True)
