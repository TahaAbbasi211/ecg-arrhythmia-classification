"""Reserve unused s00 patients before scoring any candidate policy."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from scripts.bcm_data import initial, prior, selection, relative, fetch, SUMS
from scripts.ibv_followup import download, screen
from scripts.cmr_data import prepare
from src.research import save

FILE = Path("configs/hbm.json")


def reserve():
    used = prior() | selection()["records"]
    counts = initial()["counts"]
    roles = {}
    for role, size in (("mixed", 28), ("ventricular", 22), ("control", 10)):

        def priority(k):
            c = counts[k]
            if role == "mixed":
                return min(c["V"], c["S"])
            if role == "control":
                return c["S"] if not c["V"] else 0
            return c["V"]

        pool = [
            k
            for k, c in counts.items()
            if k not in used and k not in roles and c["N"] >= 100 and priority(k) > 0
        ]
        if len(pool) < size:
            raise ValueError("Too few unused patients")
        for k in sorted(pool, key=lambda k: (-priority(k), k))[:size]:
            roles[k] = role
    names = {relative(k) + "." + ext: (k, ext) for k in roles for ext in ("hea", "dat", "atr")}
    records = {k: dict(segment=relative(k), hashes={}) for k in roles}
    with fetch("SHA256SUMS.txt", SUMS).open() as stream:
        for line in stream:
            if "_s00." in line:
                h, name = line.split()
                if name in names:
                    k, ext = names[name]
                    records[k]["hashes"][ext] = h
    seen = {r["dat"] for r in used.values()}
    if len({r["hashes"]["dat"] for r in records.values()} - seen) != len(records):
        raise ValueError("Repeated signal")
    return dict(records=records, roles=roles)


def check(item):
    k = download(item)
    return k, screen(item[1])


if __name__ == "__main__":
    data = reserve()
    with ThreadPoolExecutor(6) as pool:
        data["screen"] = dict(pool.map(check, data["records"].items()))
    if FILE.exists() and json.loads(FILE.read_text()) != data:
        raise ValueError("Reservation changed")
    save(FILE, data)
    prepare(dict(records={k: r for k, r in data["records"].items() if not data["screen"][k]["sparse"]}))
