"""Additional, explicitly enriched confirmation sample for rare S on collapsed recordings."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import wfdb
from scripts.cpa_data import SUMS, fetch, relative, manifest as first
from scripts.cpa_repeat import manifest as second
from scripts.rsn_data import manifest as consecutive
from src.research import save

FILE = Path("configs/rsn-stress.json")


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
    seen = {r["hashes"]["dat"] for r in {**first(), **second()}.values()}
    seen.update(r["dat"] for r in consecutive().values())
    rows = {}
    for i in range(560, 740):
        k = f"p{i:05}"
        row = {e: hashes.get(relative(k) + "." + e) for e in ("dat", "hea", "atr")}
        if all(row.values()) and row["dat"] not in seen:
            rows[k] = row
            seen.add(row["dat"])

    def count(k):
        a = fetch(relative(k) + ".atr", rows[k]["atr"])
        return wfdb.rdann(str(a.with_suffix("")), "atr").symbol.count("S")

    with ThreadPoolExecutor(5) as pool:
        counts = dict(zip(rows, pool.map(count, rows), strict=True))
    keys = sorted(rows, key=lambda k: (-counts[k], k))[:32]
    if len(keys) != 32 or not counts[keys[-1]]:
        raise ValueError("Insufficient S records")
    return dict(records={k: rows[k] for k in keys}, screened=counts)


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
