"""Re-extract raw features on all changed patients and historical F controls."""

import argparse
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import wfdb
from scripts.arf_cache import residual as first
from scripts.mcg_cache import residual
from scripts.ibv_cache import dataset, residual as last, TARGETS
from scripts.msv_cache import file as cache_file
from src.ibv_features import extract
from src.ibv_retrieval import retrieve as cross
from scripts.lav_cache import extract_record
from src.lav_retrieval import retrieve
from scripts.dro_report import read

from scripts.ibv_review import review, LABELS
from scripts.rsn_baseline import load
from scripts.rsn_controls import SUBJECTS
from scripts.rsn_metrics import measure
from scripts.verify_assets import digest
from src.datasets import spec
from src.ibv import policy
from src.pipeline import AAMI_MAP
from src.portable import sanitize_signal
from src.research import REPORT, RUN, save

CACHE = RUN / "ibv-replay.json"


def targets():
    return [
        k
        for rows in read("ibv-results")["records"].values()
        for k, r in rows.items()
        if r["events"] or k in TARGETS
    ]


def replay(key):
    from threadpoolctl import threadpool_limits
    import torch

    torch.set_num_threads(1)
    if key.startswith("p"):
        x, fs = load(key)
        with threadpool_limits(1):
            rows = list(review(x, fs, "icentia-" + key))
        grid, d, _ = extract_record(key)
        d.update(retrieve(d, key, read("lav-bank")))
        grid, _ = last(*residual(*first(grid, d)))
        with np.load(cache_file(key)) as f:
            a = extract(x, fs, dict(f), grid[0][grid[1] == 1])
        a.update(cross(a, key, read("ibv-bank")))
        g, _ = policy(grid, a, read("ibv-frozen"))
        for name, j in (("previous", 1), ("adaptive", -1)):
            p, pred = g[name]
            np.testing.assert_equal([r[0] for r in rows], p)
            np.testing.assert_equal([r[j] for r in rows], [LABELS[i] for i in pred])
        return dict(peaks=len(rows), changes=[int(r[0]) for r in rows if r[1] != r[-1]])
    from hashlib import sha256

    cfg = spec("incartdb")
    path = Path(cfg["path"]) / key
    for ext in (".hea", ".dat", ".atr"):
        file = path.with_suffix(ext)
        if sha256(file.read_bytes()).hexdigest() != cfg["sha256"][file.name]:
            raise ValueError("INCART source mismatch")
    raw = wfdb.rdrecord(str(path), channels=[0])
    x = sanitize_signal(raw.p_signal[:, 0], raw.fs).copy()
    x[np.rint((np.arange(8) + 0.5) * raw.fs).astype(int)] = 400
    with threadpool_limits(1):
        rows = list(review(x, raw.fs, f"incartdb-{SUBJECTS[key]}"))
    ann = wfdb.rdann(str(path), "atr")
    ids = np.array([i for i, s in enumerate(ann.symbol) if s in AAMI_MAP])
    times = np.rint(ann.sample[ids] * 360 / raw.fs).astype(int)
    y = np.array(["NSVFQ".index(AAMI_MAP[ann.symbol[i]]) for i in ids])
    expected = read("mcg-replay")["records"][key]
    out = {}
    for t in (36, 54):
        row = {}
        for name, j in (("previous", 1), ("adaptive", -1)):
            valid = [r for r in rows if r[j] not in ("", "EXCLUDED")]
            p = np.array([r[0] for r in valid], int)
            pred = np.array([LABELS.index(r[j]) for r in valid], int)
            row[name] = measure(p, times, y, t, pred)["cm"]
        np.testing.assert_equal(row["previous"], expected[str(t)]["adaptive"])
        np.testing.assert_equal(row["previous"], row["adaptive"])
        out[str(t)] = row
    return out


def sources():
    paths = [
        Path("scripts/ibv_replay.py"),
        Path("scripts/ibv_review.py"),
        REPORT / "lav-bank.json",
        REPORT / "ibv-bank.json",
        REPORT / "ibv-frozen.json",
        REPORT / "mcg-replay.json",
    ]
    return {p.as_posix(): digest(p) for p in paths}


def batch(keys):
    with ProcessPoolExecutor(3) as pool:
        return dict(zip(keys, pool.map(replay, keys), strict=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", action="store_true")
    if parser.parse_args().development:
        d = dataset()
        d = {k: v[~d["donor"]] for k, v in d.items()}
        d.update(cross(d, d["patient"], read("ibv-bank")))
        keys = set(TARGETS)
        for k in np.unique(d["patient"]):
            ix = d["patient"] == k
            grid = (d["peaks"][ix], np.ones(ix.sum(), int))
            data = {name: v[ix] for name, v in d.items()}
            if (policy(grid, data, read("ibv-frozen"))[0]["adaptive"][1] == 2).any():
                keys.add(str(k))
        keys = sorted(keys)
        print(keys, flush=True)
        save(CACHE, dict(sources=sources(), records=batch(keys + list(SUBJECTS))))
    else:
        cached = json.loads(CACHE.read_text())
        if cached["sources"] != sources():
            raise ValueError("Rebuild raw replay")
        rows = cached["records"]
        remaining = sorted(set(targets()) - set(rows))
        if remaining:
            rows.update(batch(remaining))
        expected = read("ibv-results")["records"]
        for group in expected.values():
            for k, r in group.items():
                if k in rows:
                    np.testing.assert_equal(rows[k]["changes"], [e[0] for e in r["events"]])
        save(REPORT / "ibv-replay.json", dict(sources=sources(), records=rows))
