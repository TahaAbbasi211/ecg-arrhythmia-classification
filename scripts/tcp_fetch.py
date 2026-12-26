"""Acquire new PhysioNet records by identifier without inspecting beat labels."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json

from scripts.mlf_data import fetch, manifest
from src.datasets import spec
from src.research import save

FILE = Path("configs/temporal-external.json")
DATABASES = ("stdb", "ltafdb")


def cohorts():
    result = {}
    for db in DATABASES:
        files = manifest(db)
        keys = sorted(k[:-4] for k in files if k.endswith(".atr") and "/" not in k)
        if db == "ltafdb":
            used = set(spec(db)["records"])
            keys = [key for key in keys if key not in used][:12]
        if len(keys) != (28 if db == "stdb" else 12):
            raise ValueError("Unexpected cohort size")
        result[db] = {key: {ext: files[f"{key}.{ext}"] for ext in ("hea", "atr", "dat")} for key in keys}
    return result


def acquire(db, records):
    def get(key):
        for ext, sha in records[key].items():
            fetch(db, f"{key}.{ext}", sha)
        print(db, key, flush=True)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(get, records))


if __name__ == "__main__":
    groups = cohorts()
    if FILE.exists() and json.loads(FILE.read_text()) != groups:
        raise ValueError("Manifest drift")
    save(FILE, groups)
    for db, records in groups.items():
        acquire(db, records)
