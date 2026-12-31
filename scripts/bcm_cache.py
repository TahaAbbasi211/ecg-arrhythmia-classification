"""Cache context evidence separately for sparse and native development timelines."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scripts.apv_cache import dataset as previous, stamp as upstream, native_row as previous_native, OLD
from scripts.apv_report import fresh, selection
from scripts.apv_native import cached, transfer, waveform, reserve
from scripts.msv_cache import file
from scripts.rsn_baseline import load
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.apv import policy
from src.apv_features import EXTRA as PAUSE
from src.bcm_features import extract
from src.research import REPORT, RUN

TARGETS = ("p07991", "p06487", "p04608")
DATA = RUN / "bcm-development.npz"


def development():
    rows = read("apv-results")["records"]
    return rows["development"] | rows["fresh"], rows["native_development"] | rows["native_fresh"]


def stamp():
    paths = [
        Path("src/bcm_features.py"),
        Path("scripts/bcm_cache.py"),
        Path("src/apv.py"),
        REPORT / "apv-frozen.json",
        REPORT / "apv-results.json",
    ]
    return ":".join([upstream(), *(digest(p) for p in paths)])


def residual(grid, d):
    updated = policy(grid, d, read("apv-frozen"))[0]["adaptive"]
    keep = updated[1][grid[1] == 1] == 1
    return updated, {k: v[keep] for k, v in d.items()}


def build(item):
    k, native, d = item
    if native:
        q, calls, _, _ = cached(k)
        x, fs = waveform((transfer() | reserve()["records"])[k])
    else:
        with np.load(file(k)) as f:
            q = f["q"]
            calls = f["call"] if len(q) else np.empty(0, int)
        x, fs = load(k)
    d.update(extract(x, fs, q, calls, d["peaks"]), native=np.full(len(d["peaks"]), native))
    return d


def native_row(item):
    k, r = item
    d, (p, pred, t, y) = previous_native(item)
    grid, d = residual((p, pred), d)
    q, calls, _, _ = cached(k)
    d.update(extract(*waveform(r), q, calls, d["peaks"]), native=np.ones(len(d["peaks"]), bool))
    return d, (*grid, t, y)


def queries():
    d = previous()
    hashes = selection()["records"]
    native = reserve()["records"]
    groups = development()
    jobs = [
        (k, idx == 1, r)
        for idx, group in enumerate(groups)
        for k, r in group.items()
        if r["36"]["adaptive"]["calls"][0]
    ]
    if len(set(k for k, _, _ in jobs)) != len(jobs):
        raise ValueError("Repeated development patient with queries")
    for k, mode, r in sorted(jobs, key=lambda t: t[0] not in TARGETS):
        if mode and k in native:
            row, _ = previous_native((k, native[k]))
        elif not mode and k in hashes:
            _, row, _ = fresh(k, hashes[k])
        else:
            ix = d["patient"] == k
            row = {n: v[ix] for n, v in d.items()}
        _, row = residual((row["peaks"], np.ones(len(row["peaks"]), int)), row)
        yield (
            k,
            mode,
            dict(
                {n: row[n] for n in OLD + PAUSE + ["peaks", "ref36", "ref54"]},
                patient=np.repeat(k, len(row["peaks"])),
            ),
        )


def dataset():
    with np.load(DATA) as f:
        d = dict(f)
    if d.pop("stamp").item() != stamp():
        raise ValueError("Stale context cache")
    return d


if __name__ == "__main__":
    rows = []
    with ProcessPoolExecutor(2) as pool:
        for i, row in enumerate(pool.map(build, queries()), 1):
            rows.append(row)
            if i <= 3:
                np.savez(RUN / ("bcm-" + row["patient"][0] + ".npz"), **row)
            if i % 40 == 0 or i <= 3:
                print(i, flush=True)
    np.savez(DATA, **{n: np.concatenate([r[n] for r in rows]) for n in rows[0]}, stamp=stamp())
