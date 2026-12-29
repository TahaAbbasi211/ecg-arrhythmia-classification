"""Reserve the fifth sample of unseen MGH/MF records by published S and V counts before scoring."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from scripts.ccm_mgh import manifest as third, verified_download
from scripts.sme_mgh import manifest as second
from scripts.ccm_repeat import manifest as fourth, load_signal
import wfdb
from scripts.hba_mgh import FILE as FIRST, ROOT, MANIFEST, acquire
from scripts.hba_external import leads
from scripts.sme_cache import build as previous_layer, cache as prepared
from scripts.ccm_cache import build as ccm_layer, cache as ccm_cache
from scripts.hba_cache import store, cache, group
from scripts.tcr_tail import grid
from scripts.s_data import references
from src.portable import sanitize_signal
from src.pipeline import AAMI_MAP
from src.research import save
import numpy as np

FILE = Path("configs/lsb.json")


def select():
    path = acquire("SHA256SUMS.txt", MANIFEST)
    hashes = {name: digest for digest, name in (r.split() for r in path.read_text().splitlines())}
    previous = (
        set(json.loads(FIRST.read_text())["records"])
        | set(second())
        | set(third())
        | set(fourth())
        | {"mgh001"}
    )
    seen = {hashes[k + ".dat"] for k in previous}
    counts = {}
    for name in sorted(hashes):
        if not name.startswith("mgh") or not name.endswith(".ari"):
            continue
        key = name[:-4]
        if hashes[key + ".dat"] in seen:
            continue
        acquire(name, hashes[name])
        symbols = wfdb.rdann(str(ROOT / key), "ari").symbol
        counts[key] = dict(
            s=sum(symbols.count(c) for c in "SAaJ"),
            v=sum(symbols.count(c) for c in "VE"),
            j=symbols.count("J"),
        )
    records = {}
    for arm, size in (("s", 25), ("v", 8)):
        for k in sorted(counts, key=lambda k: (-counts[k][arm], k)):
            sha = hashes[k + ".dat"]
            if sha in seen:
                continue
            seen.add(sha)
            records[k] = dict(
                **counts[k],
                sample=arm.upper(),
                hashes={ext: hashes[k + "." + ext] for ext in ("hea", "dat", "ari")},
            )
            size -= 1
            if not size:
                break
        if size:
            raise ValueError("Insufficient independent waveforms")
    return dict(screened=len(counts), records=records)


def manifest():
    return json.loads(FILE.read_text())["records"]


SCREEN = Path("configs/lsb-channels.json")


def eligible():
    rows = json.loads(SCREEN.read_text())
    if set(rows) != set(manifest()):
        raise ValueError("Missing channel screening")
    return [("mghdb", k) for k, v in rows.items() if v]


def screen(key):
    acquire(key + ".hea", manifest()[key]["hashes"]["hea"])
    header = wfdb.rdheader(str(ROOT / key))
    if header.fs != 360:
        raise ValueError("Unexpected sample rate")
    try:
        return leads(header.sig_name)
    except ValueError:
        print(key, header.sig_name[:3], flush=True)
        return []


def build(item):
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(1)
    _, key = item
    for ext, sha in manifest()[key]["hashes"].items():
        acquire(key + "." + ext, sha)
    path = str(ROOT / key)
    channels = screen(key)
    raw = load_signal(key, channels)
    signal = np.column_stack([sanitize_signal(channel, 360) for channel in raw.T])
    with threadpool_limits(1):
        a = grid(signal, 360, group(item))
    ann = wfdb.rdann(path, "ari")
    ids = np.array([i for i, s in enumerate(ann.symbol) if s in AAMI_MAP], int)
    times = ann.sample[ids].astype(int)
    labels = np.array(["NSVFQ".index(AAMI_MAP[ann.symbol[i]]) for i in ids], int)
    y, _ = references(a["p"], times, labels)
    a.update(y=y, times=times, labels=labels)
    store(item, a)
    previous_layer(item)
    ccm_layer(item)
    print(key, channels, len(a["p"]), flush=True)


def process(pair):
    key, record = pair
    if not verified_download(pair):
        raise RuntimeError(key)
    channels = screen(key)
    return key, channels


if __name__ == "__main__":
    if not FILE.exists():
        save(FILE, select())
    rows = {}
    jobs = []
    with ThreadPoolExecutor(7) as fetch, ProcessPoolExecutor(3) as pool:
        for k, channels in fetch.map(process, manifest().items()):
            rows[k] = channels
            item = ("mghdb", k)
            if channels and not (
                cache(*item).exists() and prepared(*item).exists() and ccm_cache(*item).exists()
            ):
                jobs.append(pool.submit(build, item))
        if SCREEN.exists() and json.loads(SCREEN.read_text()) != rows:
            raise ValueError("Changed follow-up sample")
        save(SCREEN, rows)
        for job in jobs:
            job.result()
