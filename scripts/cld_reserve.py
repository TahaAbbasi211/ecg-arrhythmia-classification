"""Reserve later Icentia segments by rhythm counts without using classifier output."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import numpy as np
from scipy.ndimage import median_filter
import wfdb
from scripts.ncv_reserve import (
    FILE as LATER,
    FIRST,
    LAST,
    SPV,
    PREVIOUS,
    prior,
    selection,
    initial,
    read,
    fetch,
    SUMS,
    name,
    check,
)
from src.research import save

FILE = Path("configs/cld.json")


def pool():
    past = prior() | selection()["records"]
    for path in (PREVIOUS, SPV, LAST, FIRST, LATER):
        past.update({k: r["hashes"] for k, r in json.loads(path.read_text())["records"].items()})
    exclude = set(past).union(*(b["patient"] for b in read("pic-frozen")["model"]["banks"]))
    exclude.update(s.split("/")[1] for s in json.loads(LATER.read_text())["counts"])
    counts = initial()["counts"]
    rank = sorted(
        (k for k, c in counts.items() if k not in exclude and c["N"] >= 100 and c["V"]),
        key=lambda k: (-counts[k]["V"], -counts[k]["S"], k),
    )
    return rank[:192], {r["dat"] for r in past.values()}


def burden(item):
    stem, hashes = item
    path = fetch(stem + ".atr", hashes["atr"])
    ann = wfdb.rdann(str(path.with_suffix("")), "atr")
    symbols = np.asarray(ann.symbol)
    use = symbols != "+"
    s = symbols[use]
    if not set(s) <= set("NSVQ"):
        raise ValueError("Unexpected annotation")
    counts = {c: int((s == c).sum()) for c in "NSV"}
    rr = np.diff(ann.sample[use])
    if len(rr) < 2:
        return dict(**counts, short=0, other=0)
    base = median_filter(rr, size=31, mode="nearest")[:-1]
    candidate = (s[1:-1] == "V") & (s[:-2] == "N") & (s[2:] == "N") & (rr[:-1] < 0.85 * base)
    short = rr[1:] <= 0.85 * base
    return dict(**counts, short=int((candidate & short).sum()), other=int((candidate & ~short).sum()))


def reserve():
    keys, seen = pool()
    files = {name(k, i): {} for k in keys for i in range(1, 4)}
    with fetch("SHA256SUMS.txt", SUMS).open() as stream:
        for line in stream:
            h, fn = line.split()
            stem, _, ext = fn.rpartition(".")
            if stem in files and ext in ("atr", "dat", "hea"):
                files[stem][ext] = h
    files = {s: r for s, r in files.items() if len(r) == 3 and r["dat"] not in seen}
    with ThreadPoolExecutor(12) as io:
        counts = dict(zip(files, io.map(burden, files.items()), strict=True))
    records = {}
    roles = {}
    for role, number in (("short", 14), ("other", 12), ("mixed", 6), ("control", 4)):

        def priority(s):
            c = counts[s]
            if role == "control":
                return c["S"] if not c["V"] else 0
            return min(c["V"], c["S"]) if role == "mixed" else c[role]

        for s in sorted(files, key=lambda s: (-priority(s), -counts[s]["V"], s)):
            k = s.split("/")[1]
            if k in records or counts[s]["N"] < 100 or not priority(s) or files[s]["dat"] in seen:
                continue
            records[k] = dict(segment=s, hashes=files[s])
            roles[k] = role
            seen.add(files[s]["dat"])
            if list(roles.values()).count(role) == number:
                break
        if list(roles.values()).count(role) != number:
            raise ValueError("Insufficient independent signals for " + role)
    with ThreadPoolExecutor(6) as io:
        screen = dict(io.map(check, records.items()))
    return dict(records=records, roles=roles, counts=counts, screen=screen)


if __name__ == "__main__":
    data = reserve()
    if FILE.exists() and json.loads(FILE.read_text()) != data:
        raise ValueError("Reservation changed")
    save(FILE, data)
    print("screened", len(data["counts"]), "selected", len(data["records"]))
