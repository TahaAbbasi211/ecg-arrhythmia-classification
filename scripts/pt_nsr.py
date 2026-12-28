"""Sample one S-enriched evaluation hour for each previously unused NSRDB waveform."""

from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
import wfdb
from scripts.mlf_data import fetch, manifest
from scripts.pt_external import prepare
from scripts.pv_base import CACHE
from scripts.rs_nsr import DB, KEYS, part
from src.research import save

HOUR = 128 * 3600
FOLDER = CACHE / "pt-nsr"
FILE = Path("configs/pt-nsr.json")


def keys():
    return sorted(set(json.loads(Path("configs/residual-nsrdb.json").read_text())) - set(KEYS))


def choose(samples, symbols, length):
    """Use complete hours only. Break ties with V count and then earliest time."""
    n = length // HOUR

    def counts(letter):
        return np.bincount(samples[np.asarray(symbols) == letter] // HOUR, minlength=n)[:n]

    return int(np.lexsort((np.arange(n), -counts("V"), -counts("S")))[0])


def acquire(key, hashes):
    record = {}
    for ext in ("hea", "atr"):
        name = f"{key}.{ext}"
        record[ext] = hashes[name]
        (FOLDER / name).write_bytes(fetch(DB, name, hashes[name]).read_bytes())
    path = FOLDER / key
    header = wfdb.rdheader(str(path))
    if header.fs != 128 or header.fmt != ["212", "212"]:
        raise ValueError("Unexpected NSRDB encoding")
    ann = wfdb.rdann(str(path), "atr")
    hour = choose(ann.sample, ann.symbol, header.sig_len)
    start = 3 * hour * HOUR
    end = start + 3 * HOUR
    dest = path.with_suffix(".dat")
    if not dest.exists():
        data = b"".join(part((key, a, min(a + 2**20, end))) for a in range(start, end, 2**20))
        dest.write_bytes(data)
    if dest.stat().st_size != 3 * HOUR:
        raise ValueError("Unexpected segment length")
    return dict(**record, hour=hour, segment=sha256(dest.read_bytes()).hexdigest())


def batch(items):
    import torch
    from scripts.tcp_external import models

    torch.set_num_threads(1)
    with threadpool_limits(1):
        bundle = models()
        for k, r in items:
            prepare(FOLDER, DB, k, bundle, r["hour"])


if __name__ == "__main__":
    FOLDER.mkdir(parents=True, exist_ok=True)
    hashes = manifest(DB)
    with ThreadPoolExecutor(5) as pool:
        rows = dict(zip(keys(), pool.map(lambda k: acquire(k, hashes), keys()), strict=True))
    if FILE.exists() and rows != json.loads(FILE.read_text()):
        raise ValueError("Changed NSRDB evaluation sample")
    save(FILE, rows)
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(batch, [list(rows.items())[i::2] for i in range(2)]))
