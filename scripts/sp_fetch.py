"""Fetch the remaining 28 LTAFDB prefixes disjoint from all four earlier manifests."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from scripts.mlf_data import manifest
from scripts.rs_fetch import FILE_NEW, DIRECTORY, used, prefix
from src.research import save

FILE = Path("configs/sp-ltafdb.json")


def remaining():
    prior = used() | set(json.loads(FILE_NEW.read_text()))
    hashes = manifest("ltafdb")
    keys = sorted(k[:-4] for k in hashes if k.endswith(".atr") and "/" not in k and k[:-4] not in prior)
    if len(keys) != 28:
        raise ValueError("Unexpected holdout")
    return {k: {ext: hashes[k + "." + ext] for ext in ("hea", "atr", "dat")} for k in keys}


if __name__ == "__main__":
    records = remaining()
    DIRECTORY.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(prefix, records.items()))
    if FILE.exists() and json.loads(FILE.read_text()) != records:
        raise ValueError("Source drift")
    save(FILE, records)
