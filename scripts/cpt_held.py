"""Reconstruct the untouched native comparator after freezing the policy."""

import json
import time
from concurrent.futures import ProcessPoolExecutor
from scripts.cpt_cache import build
from scripts.cpt_native import FILE, reserve
from scripts.cpt_train import sources
from scripts.dro_report import read
from scripts.apv_native import path


def jobs(records):
    for k, r in records.items():
        for _ in range(600):
            if path(k).exists():
                time.sleep(0.25)
                break
            time.sleep(2)
        else:
            raise TimeoutError(f"Missing native input {k}")
        yield k, r


if __name__ == "__main__":
    data = json.loads(FILE.read_text())
    if data != reserve() or read("cpt-frozen")["sources"] != sources():
        raise ValueError("Frozen experiment changed")
    with ProcessPoolExecutor(2) as pool:
        futures = [pool.submit(build, item) for item in jobs(data["records"])]
        for i, future in enumerate(futures, 1):
            print(i, future.result(), flush=True)
