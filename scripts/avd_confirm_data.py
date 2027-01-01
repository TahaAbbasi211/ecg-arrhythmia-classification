"""Reserve different patients after the first held evaluation."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
from scripts.avd_reserve import FILE as FIRST, pool, name, fetch, SUMS, burden, check, save

FILE = Path("configs/avd-confirmation.json")


def reserve():
    first = json.loads(FIRST.read_text())
    keys, seen = pool()
    seen.update(r["hashes"]["dat"] for r in first["records"].values())
    files = {name(k, i): {} for k in keys if k not in first["records"] for i in range(1, 7)}
    with fetch("SHA256SUMS.txt", SUMS).open() as stream:
        for line in stream:
            h, fn = line.split()
            stem, _, ext = fn.rpartition(".")
            if stem in files and ext in ("atr", "dat", "hea"):
                files[stem][ext] = h
    files = {s: r for s, r in files.items() if len(r) == 3 and r["dat"] not in seen}
    new = {s: r for s, r in files.items() if s not in first["counts"]}
    with ThreadPoolExecutor(12) as io:
        counts = dict(zip(new, io.map(burden, new.items()), strict=True))
    allcounts = first["counts"] | counts
    records = {}
    roles = {}
    for role, number in (("V", 16), ("Q", 8), ("S", 8)):
        for s in sorted(files, key=lambda s: (-allcounts[s][role], -allcounts[s]["V"], s)):
            k = s.split("/")[1]
            c = allcounts[s]
            if k in records or c["N"] < 100 or not c["V"] or not c[role] or files[s]["dat"] in seen:
                continue
            records[k] = dict(segment=s, hashes=files[s])
            roles[k] = role
            seen.add(files[s]["dat"])
            if list(roles.values()).count(role) == number:
                break
    if len(records) != 32:
        raise ValueError("Insufficient independent signals")
    with ThreadPoolExecutor(6) as io:
        screen = dict(io.map(check, records.items()))
    return dict(records=records, roles=roles, counts=counts, screen=screen)


def confirmation():
    d = json.loads(FILE.read_text())
    keys, seen = pool()
    first = json.loads(FIRST.read_text())["records"]
    seen.update(r["hashes"]["dat"] for r in first.values())
    records = d["records"]
    if (
        len(records) != 32
        or len({r["hashes"]["dat"] for r in records.values()} - seen) != 32
        or not set(records) <= set(keys) - set(first)
        or records.keys() != d["screen"].keys()
        or any(r["segment"].split("/")[1] != k for k, r in records.items())
    ):
        raise ValueError("Invalid replication sample")
    return {k: r for k, r in records.items() if not d["screen"][k]["sparse"]}


if __name__ == "__main__":
    data = reserve()
    if FILE.exists() and json.loads(FILE.read_text()) != data:
        raise ValueError("Reservation changed")
    save(FILE, data)
    print("Selected", len(data["records"]))
