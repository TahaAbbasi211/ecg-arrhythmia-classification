"""Reserve new Icentia patients from segment annotation counts before waveform scoring."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import wfdb
from scripts.cld_reserve import (
    FILE as FIRST,
    LATER,
    SPV,
    LAST,
    PREVIOUS,
    FIRST as NCV,
    prior,
    selection,
    initial,
    read,
    name,
    check,
    fetch,
    SUMS,
)
from scripts.cld_reserve_second import FILE as SECOND
from src.research import save

FILE = Path("configs/avd.json")


def pool():
    past = prior() | selection()["records"]
    for path in (PREVIOUS, SPV, LAST, NCV, LATER, FIRST, SECOND):
        past.update({k: r["hashes"] for k, r in json.loads(path.read_text())["records"].items()})
    exclude = set(past).union(*(b["patient"] for b in read("pic-frozen")["model"]["banks"]))
    exclude.update(*(b["owners"] for b in read("cld-frozen")["bank"].values()))
    for path in (LATER, FIRST):
        exclude.update(s.split("/")[1] for s in json.loads(path.read_text())["counts"])
    counts = initial()["counts"]
    rank = sorted(
        (k for k, c in counts.items() if k not in exclude and c["N"] >= 100 and c["V"]),
        key=lambda k: (-counts[k]["V"], -counts[k]["S"], k),
    )
    return rank[:192], {r["dat"] for r in past.values()}


def burden(item):
    stem, h = item
    path = fetch(stem + ".atr", h["atr"])
    s = wfdb.rdann(str(path.with_suffix("")), "atr").symbol
    if not set(s) <= set("NSVQ+"):
        raise ValueError("Unexpected annotation")
    return {c: s.count(c) for c in "NSVQ"}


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
    for role, number in (("ventricular", 24), ("mixed", 10), ("uncertain", 8), ("control", 6)):

        def priority(s):
            c = counts[s]
            return dict(
                ventricular=c["V"],
                mixed=min(c["S"], c["V"]),
                uncertain=c["Q"] if c["V"] else 0,
                control=c["S"] if not c["V"] else 0,
            )[role]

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


def held():
    data = json.loads(FILE.read_text())
    keys, seen = pool()
    records = data["records"]
    if (
        len(records) != 48
        or len({r["hashes"]["dat"] for r in records.values()} - seen) != len(records)
        or not set(records) <= set(keys)
        or set(records) != set(data["screen"])
        or any(r["segment"].split("/")[1] != k for k, r in records.items())
    ):
        raise ValueError("Invalid patient reservation")
    return {k: r for k, r in records.items() if not data["screen"][k]["sparse"]}


if __name__ == "__main__":
    data = reserve()
    if FILE.exists() and json.loads(FILE.read_text()) != data:
        raise ValueError("Reservation changed")
    save(FILE, data)
    print("screened", len(data["counts"]), "selected", len(data["records"]))
