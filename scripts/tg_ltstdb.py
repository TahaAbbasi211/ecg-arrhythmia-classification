"""Lock one previously unused, S-enriched ten-minute block per LTSTDB recording."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import wfdb
from scripts.mlf_data import ROOT, fetch
from scripts.mlf_external import SIZE, chunk, decode
from src.pipeline import AAMI_MAP
from src.research import save

DB = "ltstdb"
FILE = Path("configs/tg-ltstdb.json")
PREVIOUS = Path("configs/mlf-ltstdb.json")
MORE = Path("configs/mlf-more-ltstdb.json")


def choose(sample, symbol, length, exclude):
    count = length // SIZE
    starts = np.arange(count) * SIZE
    valid = ~np.isin(starts, list(exclude))
    labels = np.array([AAMI_MAP.get(s, "") for s in symbol])

    def counts(letter):
        return np.bincount(sample[labels == letter] // SIZE, minlength=count)[:count]

    order = np.lexsort((starts, -counts("V"), -counts("S")))
    return int(starts[order[valid[order]][0]])


def stage(key, previous, more, locked):
    row = previous[key]
    for name, digest in row["files"].items():
        fetch(DB, name, digest)
    path = str(ROOT / DB / key)
    header = wfdb.rdheader(path)
    ann = wfdb.rdann(path, "atr")
    exclude = {block["start"] for block in row["blocks"].values()}
    exclude.update(int(s) for s in more.get(key, {}))
    start = choose(ann.sample, ann.symbol, header.sig_len, exclude)
    raw = chunk(DB, key, start, header, locked.get(key, {}).get("segment"))
    result = dict(patient=row["patient"], start=start, segment=sha256(raw).hexdigest())
    print(key, start, flush=True)
    return result


def read_block(key, row):
    path = str(ROOT / DB / key)
    header = wfdb.rdheader(path)
    start = row["start"]
    signal = decode(chunk(DB, key, start, header, row["segment"]), header)[:, :2]
    ann = wfdb.rdann(path, "atr", sampfrom=start, sampto=start + SIZE - 1)
    ids = [i for i, s in enumerate(ann.symbol) if s in AAMI_MAP]
    times = np.rint((ann.sample[ids] - start) * 360 / header.fs).astype(int)
    labels = np.array(["NSVFQ".index(AAMI_MAP[ann.symbol[i]]) for i in ids], int)
    return signal, header.fs, times, labels


if __name__ == "__main__":
    previous = json.loads(PREVIOUS.read_text())
    more = json.loads(MORE.read_text())
    locked = json.loads(FILE.read_text()) if FILE.exists() else {}
    with ThreadPoolExecutor(7) as pool:
        tasks = {k: pool.submit(stage, k, previous, more, locked) for k in previous}
        rows = {k: task.result() for k, task in tasks.items()}
    if locked and rows != locked:
        raise ValueError("Changed LTSTDB sample")
    if len(rows) != 86 or len({r["patient"] for r in rows.values()}) != 80:
        raise ValueError("Unexpected LTSTDB coverage")
    save(FILE, rows)
