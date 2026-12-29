"""Lock consecutive s00 waveforms without screening annotations or detector yield."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from scripts.cpa_data import SUMS, fetch, relative, manifest as first
from scripts.cpa_repeat import manifest as second
from src.research import save

FILE = Path("configs/rsn.json")


def manifest():
    return json.loads(FILE.read_text())["records"]


def select():
    hashes = {}
    with fetch("SHA256SUMS.txt", SUMS).open() as stream:
        for line in stream:
            h, name = line.split()
            if name.startswith("p01/"):
                break
            if "_s00." in name:
                hashes[name] = h
    records, missing, duplicate = {}, [], []
    seen = {r["hashes"]["dat"] for r in {**first(), **second()}.values()}
    for i in range(480, 560):
        k = f"p{i:05}"
        row = {e: hashes.get(relative(k) + "." + e) for e in ("dat", "hea", "atr")}
        if not all(row.values()):
            missing.append(k)
        elif row["dat"] in seen:
            duplicate.append(k)
        else:
            seen.add(row["dat"])
            records[k] = row
    if not records:
        raise ValueError("No s00 data")
    return dict(records=records, missing=missing, duplicate=duplicate)


def download(k):
    for ext, h in manifest()[k].items():
        fetch(relative(k) + "." + ext, h)
    return k


if __name__ == "__main__":
    if not FILE.exists():
        save(FILE, select())
    with ThreadPoolExecutor(5) as pool:
        for key in pool.map(download, manifest()):
            print(key, flush=True)
