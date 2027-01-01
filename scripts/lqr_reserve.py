"""Reserve later Icentia segments by counts alone, without inspecting model outputs."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
from scripts.avd_confirm_data import FILE as SECOND, FIRST, pool, name, fetch, SUMS, burden, check, save

FILE = Path("configs/lqr.json")


def remaining():
    keys, seen = pool()
    for path in (FIRST, SECOND):
        records = json.loads(path.read_text())["records"]
        keys = sorted(set(keys) - set(records))
        seen.update(r["hashes"]["dat"] for r in records.values())
    return keys, seen


def reserve():
    keys, seen = remaining()
    files = {name(k, i): {} for k in keys for i in range(1, 13)}
    with fetch("SHA256SUMS.txt", SUMS).open() as stream:
        for line in stream:
            h, fn = line.split()
            stem, _, ext = fn.rpartition(".")
            if stem in files and ext in ("atr", "hea", "dat"):
                files[stem][ext] = h
    files = {s: r for s, r in files.items() if len(r) == 3 and r["dat"] not in seen}
    old = json.loads(FIRST.read_text())["counts"] | json.loads(SECOND.read_text())["counts"]
    new = {s: r for s, r in files.items() if s not in old}
    with ThreadPoolExecutor(12) as io:
        counts = dict(zip(new, io.map(burden, new.items()), strict=True))
    allcounts = old | counts
    records, roles = {}, {}
    for role, size in (("V", 34), ("S", 8), ("Q", 6)):
        for s in sorted(files, key=lambda s: (-allcounts[s][role], -allcounts[s]["V"], s)):
            k = s.split("/")[1]
            c = allcounts[s]
            if k in records or not c[role] or c["N"] < 100 or not c["V"] or files[s]["dat"] in seen:
                continue
            records[k] = dict(segment=s, hashes=files[s])
            roles[k] = role
            seen.add(files[s]["dat"])
            if list(roles.values()).count(role) == size:
                break
    if len(records) != 48:
        raise ValueError("Insufficient independent signals")
    print("Selected", len(records), flush=True)
    with ThreadPoolExecutor(6) as io:
        screen = dict(io.map(check, records.items()))
    return dict(records=records, roles=roles, counts=counts, screen=screen)


def held():
    data = json.loads(FILE.read_text())
    keys, seen = remaining()
    records = data["records"]
    if (
        len(records) != 48
        or not set(records) <= set(keys)
        or len({r["hashes"]["dat"] for r in records.values()} - seen) != 48
        or data["screen"].keys() != records.keys()
        or any(r["segment"].split("/")[1] != k for k, r in records.items())
    ):
        raise ValueError("Invalid replication sample")
    return {k: r for k, r in records.items() if not data["screen"][k]["sparse"]}


if __name__ == "__main__":
    data = reserve()
    if FILE.exists() and json.loads(FILE.read_text()) != data:
        raise ValueError("Reservation changed")
    save(FILE, data)
    print("Usable", len(held()))
