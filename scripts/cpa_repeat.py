"""Separate single-lead confirmation cohort, disjoint IDs and raw files."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import json
from scripts.cpa_data import ROOT, SUMS, fetch, relative, count, manifest as previous
from scripts.cpa_cache import cache
from scripts.rbf_external import grid, prepare, sanitize_signal, references
from scripts.cpa_cache import store, group
from src.research import save
import numpy as np
import wfdb

FILE = Path("configs/cpa-repeat.json")


def select():
    path = fetch("SHA256SUMS.txt", SUMS)
    with path.open() as stream:
        hashes = {}
        for line in stream:
            h, name = line.split()
            if name.startswith("p01/"):
                break
            if "_s00." in name:
                hashes[name] = h
    with ThreadPoolExecutor(5) as pool:
        rows = dict(pool.map(count, range(240, 480)))
    keys = [k for k in rows if rows[k]]
    for k in keys:
        name = relative(k) + ".atr"
        fetch(name, hashes[name])
    seen = {r["hashes"]["dat"] for r in previous().values()}
    records = {}
    for symbol, size in (("S", 32), ("V", 8)):
        for k in sorted(keys, key=lambda k: (-rows[k][symbol], k)):
            sha = {e: hashes[relative(k) + "." + e] for e in ("dat", "hea", "atr")}
            if sha["dat"] in seen or rows[k][symbol] == 0:
                continue
            seen.add(sha["dat"])
            records[k] = dict(stratum=symbol, counts=rows[k], hashes=sha)
            size -= 1
            if size == 0:
                break
        if size:
            raise ValueError("Insufficient independent waveforms")
    return dict(screened=len(rows), missing=[k for k in rows if not rows[k]], records=records)


def manifest():
    return json.loads(FILE.read_text())["records"]


def items():
    return [("icentia", k) for k in manifest()]


def download(k):
    for ext, h in manifest()[k]["hashes"].items():
        fetch(relative(k) + "." + ext, h)
    return k


def build(key):
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(1)
    item = ("icentia", key)
    path = str(ROOT / relative(key))
    raw = wfdb.rdrecord(path)
    if raw.fs != 250 or raw.n_sig != 1:
        raise ValueError("Unexpected signal")
    signal = sanitize_signal(raw.p_signal[:, 0], raw.fs)
    with threadpool_limits(1):
        a = grid(np.repeat(signal[:, None], 2, axis=1), raw.fs, group(item))
        out = prepare(a, group(item))
    ann = wfdb.rdann(path, "atr")
    ids = np.flatnonzero(np.asarray(ann.symbol) != "+")
    times = np.rint(ann.sample[ids] * 360 / raw.fs).astype(int)
    labels = np.array(["NSVFQ".index(ann.symbol[i]) for i in ids], int)
    counts = manifest()[key]["counts"]
    if {s: ann.symbol.count(s) for s in counts} != counts:
        raise ValueError("Annotation mismatch")
    y, _ = references(a["p"], times, labels)
    out.update(y=y, times=times, labels=labels, **{k: a[k] for k in ("p", "base", "keep")})
    store(out, item)
    print(key, len(a["p"]), flush=True)


if __name__ == "__main__":
    if not FILE.exists():
        save(FILE, select())
    with ThreadPoolExecutor(5) as io, ProcessPoolExecutor(3) as pool:
        jobs = []
        for key in io.map(download, manifest()):
            if not cache("icentia", key).exists():
                jobs.append(pool.submit(build, key))
        for job in jobs:
            job.result()
