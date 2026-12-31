"""Re-extract raw features on all changed patients and historical F controls."""

import argparse
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import wfdb
from scripts.bcm_cache import dataset, TARGETS, native_row
from scripts.bcm_native import FILE as NATIVE
from scripts.apv_native import transfer, waveform, reserve
from scripts.bcm_cache import residual as current
from src.bcm_features import extract as context
from scripts.dro_report import read
from scripts.bcm_review import review, LABELS
from scripts.rsn_baseline import load
from scripts.rsn_controls import SUBJECTS
from scripts.rsn_metrics import measure
from scripts.verify_assets import digest
from src.datasets import spec
from src.bcm import policy
from src.pipeline import AAMI_MAP
from src.portable import sanitize_signal
from src.research import REPORT, RUN, save

CACHE = RUN / "bcm-replay.json"


def targets():
    return [
        k for rows in read("bcm-results")["records"].values() for k, r in rows.items() if r["events"]
    ]


def replay(key):
    from threadpoolctl import threadpool_limits
    import torch

    torch.set_num_threads(1)
    if key.startswith("p"):
        later = transfer() | reserve()["records"] | json.loads(NATIVE.read_text())["records"]
        if key in later:
            mode = "native"
            x, fs = waveform(later[key])
            d, (p, prior, _, _) = native_row((key, later[key]))
            g, _ = policy((p, prior), d, read("bcm-frozen"))
        else:
            from scripts.arf_cache import residual as first
            from scripts.mcg_cache import residual
            from scripts.ibv_cache import residual as last
            from scripts.apv_cache import residual as remaining
            from scripts.lav_cache import extract_record
            from src.lav_retrieval import retrieve
            from src.ibv_features import extract as morphology
            from src.ibv_retrieval import retrieve as cross
            from src.apv_features import extract
            from scripts.msv_cache import file as msfile

            mode = "sparse"
            x, fs = load(key)
            grid, d, _ = extract_record(key)
            d.update(retrieve(d, key, read("lav-bank")))
            grid, _ = last(*residual(*first(grid, d)))
            with np.load(msfile(key)) as f:
                a = dict(f)
            d = morphology(x, fs, a, grid[0][grid[1] == 1])
            d.update(cross(d, key, read("ibv-bank")))
            grid, d = remaining(grid, d)
            peaks = grid[0][grid[1] == 1]
            d.update(peaks=peaks, **extract(x, fs, a, peaks))
            grid, d = current(grid, d)
            d.update(
                context(x, fs, a["q"], a["call"] if len(a["q"]) else np.empty(0, int), d["peaks"]),
                native=np.zeros(len(d["peaks"]), bool),
            )
            g, _ = policy(grid, d, read("bcm-frozen"))
        with threadpool_limits(1):
            rows = list(review(x, fs, "icentia-" + key, mode))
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
    expected = read("apv-replay")["records"][key]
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
        Path("scripts/bcm_replay.py"),
        Path("scripts/bcm_review.py"),
        REPORT / "lav-bank.json",
        REPORT / "ibv-bank.json",
        REPORT / "ibv-frozen.json",
        REPORT / "apv-frozen.json",
        REPORT / "apv-replay.json",
        REPORT / "bcm-frozen.json",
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
        keys = set(TARGETS)
        for k in np.unique(d["patient"]):
            ix = d["patient"] == k
            grid = (d["peaks"][ix], np.ones(ix.sum(), int))
            data = {name: v[ix] for name, v in d.items()}
            if (policy(grid, data, read("bcm-frozen"))[0]["adaptive"][1] == 2).any():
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
        expected = read("bcm-results")["records"]
        for group in expected.values():
            for k, r in group.items():
                if k in rows and (r["events"] or k in TARGETS):
                    np.testing.assert_equal(rows[k]["changes"], [e[0] for e in r["events"]])
        save(REPORT / "bcm-replay.json", dict(sources=sources(), records=rows))
