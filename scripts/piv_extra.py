"""Reserve the remaining EDB half hour and another unused long-recording hour."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import wfdb
from scripts.mst_additional import FILE as FIRST
from scripts.mar_more import FILE as SECOND, records as previous
from scripts.pv_base import CACHE
from scripts.s_data import references
from src.datasets import spec
from src.pipeline import AAMI_MAP
from src.research import save

FILE = Path("configs/piv-extra.json")


def cache(d, k):
    return CACHE / f"piv-input-{d}-{k}.npz"


def records():
    return [r for r in previous() if r[0] != "mitdb"]


def build(item):
    import torch
    from threadpoolctl import threadpool_limits
    from scripts.mst_signal import prepare
    from scripts.cpr_cache import residual

    torch.set_num_threads(1)
    db, k = item
    cfg = spec(db)
    path = Path(cfg["path"]) / k
    for ext in (".hea", ".atr", ".dat"):
        file = path.with_suffix(ext)
        if sha256(file.read_bytes()).hexdigest() != cfg["sha256"][file.name]:
            raise ValueError(f"Changed input {file}")
    h = wfdb.rdheader(str(path))
    ann = wfdb.rdann(str(path), "atr")
    size = int(h.fs) * (1800 if db == "edb" else 3600)
    first = 1 if db == "edb" else 6
    count = h.sig_len // size
    ids = np.array([i for i, s in enumerate(ann.symbol) if s in AAMI_MAP], int)
    labels = np.array(["NSVFQ".index(AAMI_MAP[ann.symbol[i]]) for i in ids], int)
    blocks = ann.sample[ids] // size
    counts = np.bincount(blocks[labels == 1], minlength=count)[:count]
    key = db + "-" + k
    used = {json.loads(file.read_text())[key]["start"] for file in (FIRST, SECOND)}
    possible = [i for i in range(first, count) if i * size not in used]
    block = max(possible, key=lambda i: counts[i])
    start = block * size
    r = wfdb.rdrecord(
        str(path), sampfrom=start, sampto=start + size, channels=[0, 1], physical=db != "ltdb"
    )
    signal = r.d_signal.astype(float) / 200 if db == "ltdb" else r.p_signal
    with threadpool_limits(1):
        grid = prepare(signal, h.fs)
        inputs = {n: grid[n] for n in ("p", "base", "keep")}
        inputs.update(residual(*(grid[n] for n in ("prior", "keep", "idx", "x", "w"))))
    use = blocks == block
    times = np.rint((ann.sample[ids[use]] - start) * 360 / h.fs).astype(int)
    labels = labels[use]
    y, _ = references(inputs["p"], times, labels)
    np.savez_compressed(cache(db, k), **inputs, y=y, times=times, labels=labels)
    print(db, k, start, flush=True)
    return db + "-" + k, dict(start=start, size=size, fs=int(h.fs))


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        rows = dict(pool.map(build, records()))
    if FILE.exists() and rows != json.loads(FILE.read_text()):
        raise ValueError("Changed temporal sample")
    save(FILE, rows)
