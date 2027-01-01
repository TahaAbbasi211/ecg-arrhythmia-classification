"""Reserve all remaining patients with a short triple, then ten with longer intervals."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from scripts.cld_reserve import FILE as FIRST, pool, fetch, SUMS, check, save

FILE = Path("configs/cld-second.json")


def reserve():
    first = json.loads(FIRST.read_text())
    _, seen = pool()
    seen.update(r["hashes"]["dat"] for r in first["records"].values())
    counts = first["counts"]
    roles = {}
    selected = {}
    for role in ("short", "other"):
        for stem in sorted(counts, key=lambda s: (-counts[s][role], -counts[s]["V"], s)):
            k = stem.split("/")[1]
            if (
                k in selected
                or k in first["records"]
                or counts[stem]["N"] < 100
                or not counts[stem][role]
            ):
                continue
            roles[k] = role
            selected[k] = stem
            if role == "other" and list(roles.values()).count(role) == 10:
                break
    hashes = {stem: {} for stem in selected.values()}
    with fetch("SHA256SUMS.txt", SUMS).open() as stream:
        for line in stream:
            h, fn = line.split()
            stem, _, ext = fn.rpartition(".")
            if stem in hashes and ext in ("atr", "dat", "hea"):
                hashes[stem][ext] = h
    records = {k: dict(segment=s, hashes=hashes[s]) for k, s in selected.items()}
    if len(records) != 24 or len({r["hashes"]["dat"] for r in records.values()} - seen) != 24:
        raise ValueError("Invalid replication sample")
    with ThreadPoolExecutor(6) as io:
        screen = dict(io.map(check, records.items()))
    return dict(records=records, roles=roles, screen=screen)


if __name__ == "__main__":
    data = reserve()
    if FILE.exists() and json.loads(FILE.read_text()) != data:
        raise ValueError("Reservation changed")
    save(FILE, data)
    print("Selected", len(data["records"]))
