"""Confirm on later segments from previously unused patients selected by aggregate counts."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from scipy.ndimage import median_filter
import wfdb
from scripts.ibv_followup import name
from scripts.ncv_data import (
    FILE as FIRST,
    LAST,
    FIRST as SPV,
    PREVIOUS,
    prior,
    selection,
    initial,
    fetch,
    SUMS,
    check,
)
from scripts.ncv_train import read
from src.research import save

FILE = Path("configs/ncv-confirmation.json")


def unused():
    used = prior() | selection()["records"]
    for path in (PREVIOUS, SPV, LAST, FIRST):
        used.update({k: r["hashes"] for k, r in json.loads(path.read_text())["records"].items()})
    exclude = set(used).union(*(b["patient"] for b in read("pic-frozen")["model"]["banks"]))
    counts = initial()["counts"]
    rank = sorted(
        (k for k, r in counts.items() if k not in exclude and r["N"] >= 100 and r["V"]),
        key=lambda k: (-counts[k]["V"], -counts[k]["S"], k),
    )
    return rank[:128], {r["dat"] for r in used.values()}


def burden(item):
    stem, hashes = item
    path = fetch(stem + ".atr", hashes["atr"])
    ann = wfdb.rdann(str(path.with_suffix("")), "atr")
    s = np.asarray(ann.symbol)
    use = s != "+"
    s = s[use]
    if not set(s) <= set("NSVQ"):
        raise ValueError("Unexpected symbols")
    counts = {c: int((s == c).sum()) for c in "NSV"}
    rr = np.diff(ann.sample[use])
    if len(rr) < 2:
        return dict(**counts, short=0)
    base = median_filter(rr, size=31, mode="nearest")[:-1]
    short = (s[1:-1] == "V") & (s[:-2] == "N") & (s[2:] == "N")
    short &= (rr[:-1] < 0.85 * base) & (rr[1:] <= 0.85 * base)
    return dict(**counts, short=int(short.sum()))


def reserve():
    keys, seen = unused()
    pool = {name(k, i): {} for k in keys for i in range(1, 4)}
    with fetch("SHA256SUMS.txt", SUMS).open() as stream:
        for line in stream:
            h, fn = line.split()
            stem, _, ext = fn.rpartition(".")
            if stem in pool and ext in ("atr", "dat", "hea"):
                pool[stem][ext] = h
    pool = {k: r for k, r in pool.items() if len(r) == 3 and r["dat"] not in seen}
    with ThreadPoolExecutor(12) as io:
        counts = dict(zip(pool, io.map(burden, pool.items()), strict=True))
    records = {}
    for stem in sorted(counts, key=lambda s: (-counts[s]["short"], -counts[s]["V"], -counts[s]["S"], s)):
        k = stem.split("/")[1]
        if (
            k in records
            or counts[stem]["N"] < 100
            or counts[stem]["V"] == 0
            or pool[stem]["dat"] in seen
        ):
            continue
        records[k] = dict(segment=stem, hashes=pool[stem])
        seen.add(pool[stem]["dat"])
        if len(records) == 24:
            break
    if len(records) != 24:
        raise ValueError("Insufficient independent signals")
    with ThreadPoolExecutor(6) as io:
        screen = dict(io.map(check, records.items()))
    return dict(records=records, counts=counts, screen=screen)


if __name__ == "__main__":
    data = reserve()
    if FILE.exists() and json.loads(FILE.read_text()) != data:
        raise ValueError("Reservation changed")
    save(FILE, data)
    print("screened", len(data["counts"]), "selected", len(data["records"]))
