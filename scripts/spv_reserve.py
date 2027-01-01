"""Reserve a second, short-interval enriched cohort using annotation counts only."""

import json
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.ndimage import median_filter
import wfdb
from scripts.spv_data import (
    FILE as FIRST,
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

FILE = Path("configs/spv-confirmation.json")


def count(item):
    k, r = item
    path = fetch(relative(k) + ".atr", r["atr"])
    ann = wfdb.rdann(str(path.with_suffix("")), "atr")
    symbols = np.asarray(ann.symbol)
    use = np.isin(symbols, ["N", "S", "V"])
    rr = np.diff(ann.sample[use])
    normal = median_filter(rr, size=31, mode="nearest")
    return int(
        np.sum(
            (symbols[use][1:-1] == "V") & (rr[:-1] < 0.75 * normal[:-1]) & (rr[1:] <= 0.85 * normal[:-1])
        )
    )


def reserve():
    used = prior() | selection()["records"]
    for path in (PREVIOUS, FIRST):
        used.update({k: r["hashes"] for k, r in json.loads(path.read_text())["records"].items()})
    counts = initial()["counts"]
    candidates = {k: {} for k, r in counts.items() if k not in used and r["N"] >= 100 and r["V"] >= 2}
    index = {relative(k): k for k in candidates}
    with fetch("SHA256SUMS.txt", SUMS).open() as stream:
        for line in stream:
            if "_s00." in line:
                h, name = line.split()
                stem, _, ext = name.rpartition(".")
                if stem in index and ext in ("hea", "atr", "dat"):
                    candidates[index[stem]][ext] = h
    with ThreadPoolExecutor(5) as pool:
        burden = dict(zip(candidates, pool.map(count, candidates.items()), strict=True))
    seen = {r["dat"] for r in used.values()}
    roles = {}
    records = {}
    for role, number in (("mixed", 8), ("ventricular", 16)):
        pool = [k for k in candidates if burden[k] and (role != "mixed" or counts[k]["S"])]
        for k in sorted(pool, key=lambda k: (-burden[k], -counts[k]["V"], k)):
            h = candidates[k]
            if h["dat"] in seen:
                continue
            seen.add(h["dat"])
            roles[k] = role
            records[k] = dict(segment=relative(k), hashes=h)
            if list(roles.values()).count(role) == number:
                break
        if list(roles.values()).count(role) != number:
            raise ValueError("Insufficient independent short-pause cases")
    return dict(records=records, roles=roles, screening_counts={k: burden[k] for k in records})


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
