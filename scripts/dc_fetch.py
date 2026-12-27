"""Inventory reviewed SLPDB annotations and verify every F-positive recording."""

import json
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256
from pathlib import Path
import wfdb
from scripts.mlf_data import ROOT, manifest, fetch
from scripts.rs_nsr import part
from src.research import save

SOURCE = Path("configs/change-slpdb.json")
DB = "slpdb"


def prepare():
    files = manifest(DB)
    records = {}
    keys = sorted(k[:-4] for k in files if k.endswith(".ecg") and "/" not in k)
    for k in keys:
        path = fetch(DB, k + ".ecg", files[k + ".ecg"])
        ann = wfdb.rdann(str(path.with_suffix("")), "ecg")
        count = ann.symbol.count("F")
        records[k] = dict(F=count, ecg=files[k + ".ecg"])
        if not count:
            continue
        print(k, count, flush=True)
        fetch(DB, k + ".hea", files[k + ".hea"])
        h = wfdb.rdheader(str(ROOT / DB / k))
        if h.sig_name[0] != "ECG" or set(h.fmt) != {"212"}:
            raise ValueError("Unexpected ECG encoding")
        size = h.sig_len * h.n_sig * 3 // 2
        dat = ROOT / DB / (k + ".dat")
        if not dat.exists():
            chunk = 2**20
            spans = [(k, i, min(size, i + chunk)) for i in range(0, size, chunk)]
            with ThreadPoolExecutor(5) as pool:
                raw = b"".join(pool.map(partial(part, db=DB), spans))
            if sha256(raw).hexdigest() != files[k + ".dat"]:
                raise ValueError("Corrupt signal")
            dat.write_bytes(raw)
        fetch(DB, k + ".dat", files[k + ".dat"])
        records[k].update(hea=files[k + ".hea"], dat=files[k + ".dat"])
    if len(records) != 18 or (SOURCE.exists() and records != json.loads(SOURCE.read_text())):
        raise ValueError("SLPDB inventory drift")
    save(SOURCE, records)


if __name__ == "__main__":
    prepare()
