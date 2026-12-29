"""Reserve unused SDDB windows and four single-channel MGH stress tests."""

import json
from hashlib import sha256
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import numpy as np
import wfdb
from scripts.mlf_data import ROOT as SD, fetch
from scripts.mlf_external import SIZE, chunk, decode
from scripts.lsb_mgh import (
    FIRST,
    ROOT,
    acquire,
    load_signal,
    sanitize_signal,
    grid,
    AAMI_MAP,
    references,
)
from scripts.lsb_cache import cache, residual as remaining, group as prior_group
from scripts.hba_cache import residual as earlier
from scripts.sme_cache import residual
from scripts.ccm_cache import source
from src.ccm_memory import residual as memory
from scripts.lsb_train import SECOND, THIRD, FOURTH, FILE as FIFTH
from src.research import save

FILE = Path("configs/rbf.json")
SINGLE = {"mgh074": 1, "mgh204": 1, "mgh237": 1, "mgh246": 0}


def manifest():
    return json.loads(FILE.read_text())


def items():
    return [("sddb", k) for k in manifest()] + [("mghdb", k) for k in SINGLE]


def select():
    prior = json.loads(Path("configs/mlf-sddb.json").read_text())
    more = json.loads(Path("configs/mlf-more-sddb.json").read_text())

    def choose(k):
        for name, h in prior[k]["files"].items():
            fetch("sddb", name, h)
        path = str(SD / "sddb" / k)
        ann = wfdb.rdann(path, "atr")
        h = wfdb.rdheader(path)
        skip = set(map(int, more.get(k, {}))) | {i["start"] for i in prior[k]["blocks"].values()}
        t = ann.sample[np.isin(ann.symbol, [s for s, c in AAMI_MAP.items() if c == "S"])]
        counts = np.bincount(t // SIZE, minlength=h.sig_len // SIZE)
        start = max(
            (j for j in range(0, h.sig_len - SIZE + 1, SIZE) if j not in skip),
            key=lambda j: counts[j // SIZE],
        )
        raw = chunk("sddb", k, start, h)
        print(k, start, flush=True)
        return dict(start=start, files=prior[k]["files"], sha256=sha256(raw).hexdigest())

    with ThreadPoolExecutor(5) as pool:
        return dict(zip(prior, pool.map(choose, prior), strict=True))


def single(key):
    rows = [json.loads(path.read_text())["records"] for path in (FIRST, SECOND, THIRD, FOURTH, FIFTH)]
    return next(r[key] for r in rows if key in r)


def load(item):
    d, k = item
    if d == "sddb":
        r = manifest()[k]
        for name, h in r["files"].items():
            fetch(d, name, h)
        path = str(SD / d / k)
        h = wfdb.rdheader(path)
        start = r["start"]
        raw = decode(chunk(d, k, start, h, r["sha256"]), h)
        return path, raw, h.fs, start, "atr"
    for ext, h in single(k)["hashes"].items():
        acquire(k + "." + ext, h)
    path = str(ROOT / k)
    raw = load_signal(k, [SINGLE[k]])
    if wfdb.rdheader(path).fs != 360 or raw.shape[1] != 1:
        raise ValueError("Unexpected MGH signal")
    # Emulate tied inputs only as a stress test. There is one physical lead.
    return path, np.repeat(raw, 2, axis=1), 360, 0, "ari"


def group(item):
    return "-".join(item) if item[0] in ("sddb", "stdb") else prior_group(item)


def prepare(row, person):
    previous = earlier(row, person)
    previous["keep"] = row["keep"]
    a = residual(previous, person)
    a["keep"] = row["keep"]
    a = memory(a, person, source())
    a["keep"] = row["keep"]
    return remaining(a, person)


def build(item):
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(1)
    path, raw, fs, start, ext = load(item)
    signal = np.column_stack([sanitize_signal(channel, fs) for channel in raw.T])
    with threadpool_limits(1):
        a = grid(signal, fs, group(item))
        out = prepare(a, group(item))
    ann = wfdb.rdann(path, ext, sampfrom=start, sampto=start + len(signal) - 1)
    ids = np.array([i for i, s in enumerate(ann.symbol) if s in AAMI_MAP], int)
    times = np.rint((ann.sample[ids] - start) * 360 / fs).astype(int)
    labels = np.array(["NSVFQ".index(AAMI_MAP[ann.symbol[i]]) for i in ids], int)
    y, _ = references(a["p"], times, labels)
    np.savez_compressed(
        cache(*item), **out, y=y, times=times, labels=labels, **{k: a[k] for k in ("p", "base", "keep")}
    )
    print(item, len(a["p"]), flush=True)


if __name__ == "__main__":
    if not FILE.exists():
        save(FILE, select())
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(build, items()))
