"""Reserve a second, disjoint sample before testing restricted N restoration."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from scripts.avd_reserve import (
    prior,
    selection,
    PREVIOUS,
    SPV,
    LAST,
    NCV,
    LATER,
    FIRST,
    SECOND,
    read,
    initial,
    pool,
)
from scripts.pnm_reserve import PATH, fetch, SUMS, save, burden, name, download
from scripts.lqr_reserve import FILE as LQR
from scripts.lqr_replication import MANIFEST
from scripts.avd_confirm_data import FILE as CONFIRM, FIRST as AVD

FILE = Path("configs/pnm-confirmation.json")


def unused():
    past = prior() | selection()["records"]
    for path in (PREVIOUS, SPV, LAST, NCV, LATER, FIRST, SECOND, AVD, CONFIRM, LQR, MANIFEST, PATH):
        past.update({k: r["hashes"] for k, r in json.loads(path.read_text())["records"].items()})
    exclude = set(past).union(*(b["patient"] for b in read("pic-frozen")["model"]["banks"]))
    exclude.update(*(b["owners"] for b in read("cld-frozen")["bank"].values()))
    for path in (LATER, FIRST):
        exclude.update(s.split("/")[1] for s in json.loads(path.read_text())["counts"])
    exclude.update(pool()[0])
    counts = initial()["counts"]
    keys = sorted(
        (k for k, c in counts.items() if k not in exclude and c["N"] >= 100 and c["V"]),
        key=lambda k: (-counts[k]["V"], -counts[k]["S"], k),
    )
    return keys[:96], {r["dat"] for r in past.values()}


def reserve():
    keys, seen = unused()
    files = {name(k, i): {} for k in keys for i in range(1, 7)}
    with fetch("SHA256SUMS.txt", SUMS).open() as stream:
        for line in stream:
            h, fn = line.split()
            stem, _, ext = fn.rpartition(".")
            if stem in files and ext in ("atr", "dat", "hea"):
                files[stem][ext] = h
    files = {s: h for s, h in files.items() if len(h) == 3 and h["dat"] not in seen}
    with ThreadPoolExecutor(12) as io:
        counts = dict(zip(files, io.map(burden, files.items()), strict=True))
    records = {}
    for role, limit in (("V", 16), ("S", 24)):
        for s in sorted(files, key=lambda s: (-counts[s][role], -counts[s]["V"], s)):
            k = s.split("/")[1]
            if (
                k not in records
                and counts[s]["V"]
                and counts[s]["N"] >= 100
                and files[s]["dat"] not in seen
            ):
                records[k] = dict(segment=s, hashes=files[s])
                seen.add(files[s]["dat"])
            if len(records) == limit:
                break
    if len(records) != 24:
        raise ValueError("Too few independent records")
    return dict(records=records, counts=counts)


def confirmation():
    data = json.loads(FILE.read_text())
    records = data["records"]
    keys, seen = unused()
    if (
        len(records) != 24
        or not set(records) <= set(keys)
        or len({r["hashes"]["dat"] for r in records.values()} - seen) != 24
        or any(k != r["segment"].split("/")[1] for k, r in records.items())
    ):
        raise ValueError("Invalid replication sample")
    return records


if __name__ == "__main__":
    data = reserve()
    if FILE.exists() and json.loads(FILE.read_text()) != data:
        raise ValueError("Changed reservation")
    save(FILE, data)
    records = confirmation()
    print(len(records), sum(data["counts"][r["segment"]]["V"] for r in records.values()), flush=True)
    with ThreadPoolExecutor(6) as pool_io:
        list(pool_io.map(download, records.items()))
