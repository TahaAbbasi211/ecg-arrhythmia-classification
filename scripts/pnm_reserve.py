"""Reserve the remaining Icentia patients using annotation counts alone."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
from scripts.lqr_reserve import FIRST, SECOND, FILE, remaining, fetch, SUMS, save, burden, name
from scripts.lqr_replication import MANIFEST
from scripts.ibv_followup import download

PATH = Path("configs/pnm.json")


def pool():
    keys, seen = remaining()
    for path in (FILE, MANIFEST):
        rows = json.loads(path.read_text())["records"]
        keys = sorted(set(keys) - set(rows))
        seen.update(r["hashes"]["dat"] for r in rows.values())
    return keys, seen


def reserve():
    keys, seen = pool()
    files = {name(k, i): {} for k in keys for i in range(1, 25)}
    with fetch("SHA256SUMS.txt", SUMS).open() as stream:
        for line in stream:
            h, fn = line.split()
            stem, _, ext = fn.rpartition(".")
            if stem in files and ext in ("atr", "dat", "hea"):
                files[stem][ext] = h
    files = {s: h for s, h in files.items() if len(h) == 3 and h["dat"] not in seen}
    counts = {}
    for path in (FIRST, SECOND, FILE):
        counts.update(json.loads(path.read_text())["counts"])
    new = {s: h for s, h in files.items() if s not in counts}
    with ThreadPoolExecutor(12) as io:
        counts.update(dict(zip(new, io.map(burden, new.items()), strict=True)))
    records = {}
    for s in sorted(files, key=lambda s: (-counts[s]["V"], -counts[s]["Q"], s)):
        k = s.split("/")[1]
        if k not in records and counts[s]["N"] >= 100 and files[s]["dat"] not in seen:
            records[k] = dict(segment=s, hashes=files[s])
            seen.add(files[s]["dat"])
    if set(keys) != set(records) or len(keys) != 40:
        raise ValueError("Missing patients")
    return dict(records=records, counts={s: counts[s] for s in files})


def independent():
    records = json.loads(PATH.read_text())["records"]
    keys, seen = pool()
    if (
        len(records) != 40
        or set(keys) != set(records)
        or len({r["hashes"]["dat"] for r in records.values()} - seen) != 40
        or any(r["segment"].split("/")[1] != k for k, r in records.items())
    ):
        raise ValueError("Changed reservation")
    return records


if __name__ == "__main__":
    data = reserve()
    if PATH.exists() and json.loads(PATH.read_text()) != data:
        raise ValueError("Changed reservation")
    save(PATH, data)
    records = independent()
    print(len(records), sum(data["counts"][r["segment"]]["V"] for r in records.values()), flush=True)
    with ThreadPoolExecutor(6) as pool_io:
        list(pool_io.map(download, records.items()))
