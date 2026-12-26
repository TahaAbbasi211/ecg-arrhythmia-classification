"""Acquire new PhysioNet records by identifier without inspecting beat labels."""

from concurrent.futures import ThreadPoolExecutor
import argparse
from pathlib import Path
import json

from scripts.mlf_data import fetch, manifest
from src.datasets import spec
from src.research import save

FILE = Path("configs/temporal-external.json")
EXTRA = Path("configs/temporal-confirmation.json")
CONFIRMATION = "ltafdb2"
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


def additional():
    files = manifest("ltafdb")
    used = set(spec("ltafdb")["records"]) | set(json.loads(FILE.read_text())["ltafdb"])
    keys = sorted(k[:-4] for k in files if k.endswith(".atr") and "/" not in k and k[:-4] not in used)[
        :16
    ]
    if len(keys) != 16:
        raise ValueError("Missing new records")
    return {
        "ltafdb": {key: {ext: files[f"{key}.{ext}"] for ext in ("hea", "atr", "dat")} for key in keys}
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--additional", action="store_true")
    extra = parser.parse_args().additional
    groups = additional() if extra else cohorts()
    dest = EXTRA if extra else FILE
    if dest.exists() and json.loads(dest.read_text()) != groups:
        raise ValueError("Manifest drift")
    save(dest, groups)
    for db, records in groups.items():
        acquire(db, records)
