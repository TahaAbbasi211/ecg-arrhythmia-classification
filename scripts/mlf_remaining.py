"""Inventory remaining complete ten-minute blocks with F. Do not select by model outputs."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import numpy as np
import wfdb
from scripts.mlf_external import ROOT, SIZE, SOURCES, chunk


def prepare(db):
    records = json.loads(Path(f"configs/mlf-{db}.json").read_text())
    path = Path(f"configs/mlf-more-{db}.json")
    locked = json.loads(path.read_text()) if path.exists() else None
    work = []

    def index(key):
        base = str(ROOT / db / key)
        h = wfdb.rdheader(base)
        a = wfdb.rdann(base, "atr")
        f = a.sample[np.array(a.symbol) == "F"]
        excluded = {b["start"] for b in records[key]["blocks"].values()}
        starts = [
            int(i * SIZE)
            for i in np.unique(f // SIZE)
            if (i + 1) * SIZE <= h.sig_len and i * SIZE not in excluded
        ]
        return [(key, s, h) for s in starts]

    def fetch(args):
        key, start, h = args
        expected = locked[key][str(start)] if locked else None
        raw = chunk(db, key, start, h, expected)
        return key, start, hashlib.sha256(raw).hexdigest()

    result = {}
    with ThreadPoolExecutor(5) as pool:
        for items in pool.map(index, records):
            work.extend(items)
        print(db, len(work), flush=True)
        for i, (k, s, v) in enumerate(pool.map(fetch, work)):
            result.setdefault(k, {})[str(s)] = v
            if i % 10 == 0:
                print(db, i, flush=True)
    if locked and result != locked:
        raise ValueError("Changed inventory")
    if not locked:
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    for db in SOURCES:
        prepare(db)
