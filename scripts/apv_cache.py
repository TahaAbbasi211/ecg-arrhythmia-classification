"""Reconstruct the last S timeline and cache the new development features."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import wfdb
from scripts.apv_native import cached, transfer, waveform, fetch, stamp as native_stamp
from scripts.ibv_cache import dataset as previous, stamp as upstream
from scripts.ibv_report import fresh, selection
from scripts.lpr_audit import labels
from scripts.rsn_metrics import measure
from scripts.msv_cache import file
from scripts.rsn_baseline import load
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.ibv import policy
from src.ibv_retrieval import retrieve
from src.apv_features import extract
from src.msv import scales
from src.rsn import normalize, verify
from src.research import REPORT, RUN

TARGETS = ("p04608", "p07908", "p10432", "p10400", "p01773")
DATA = RUN / "apv-development.npz"
OLD = "valid offset height band jitter call wide slope broad v_short v_wide v_slope peers coupling repeat local margin dist_v".split()


def development():
    rows = read("ibv-results")["records"]
    return rows["development"] | rows["fresh"]


def stamp():
    paths = [
        Path("src/apv_features.py"),
        Path("scripts/apv_cache.py"),
        Path("src/ibv.py"),
        REPORT / "ibv-frozen.json",
        REPORT / "ibv-bank.json",
        REPORT / "ibv-results.json",
        REPORT / "ibv-transfer.json",
    ]
    return ":".join([upstream(), native_stamp(), *(digest(p) for p in paths)])


def residual(grid, d):
    updated = policy(grid, d, read("ibv-frozen"))[0]["adaptive"]
    keep = updated[1][grid[1] == 1] == 1
    return updated, {k: v[keep] for k, v in d.items()}


def build(item):
    k, d = item
    with np.load(file(k)) as f:
        d.update(extract(*load(k), dict(f), d["peaks"]))
    return d


def native_features(x, fs, p, original, prior, d):
    clean, veto = normalize(x, fs)
    a = verify(clean, veto, fs, p)
    a.update(scales(clean, fs, p)[0])
    a.update(q=p, call=original)
    keep = prior[original == 1] == 1
    row = {n: d[n][keep] for n in OLD}
    row.update(peaks=p[prior == 1])
    row.update(extract(x, fs, a, row["peaks"]))
    return row


def native_row(item):
    k, r = item
    p, original, prior, d = cached(k)
    for ext, h in r["hashes"].items():
        fetch(r["segment"] + "." + ext, h)
    x, fs = waveform(r)
    row = native_features(x, fs, p, original, prior, d)
    ann = wfdb.rdann(str(fetch(r["segment"] + ".atr", r["hashes"]["atr"]).with_suffix("")), "atr")
    keep = np.flatnonzero(np.asarray(ann.symbol) != "+")
    t = np.rint(ann.sample[keep] * 360 / fs).astype(int)
    y = np.array(["NSVFQ".index(ann.symbol[i]) for i in keep], int)
    row.update(patient=np.repeat(k, len(row["peaks"])))
    for tol in (36, 54):
        row["ref" + str(tol)] = labels(p, t, y, tol)[prior == 1]
    return row, (p, prior, t, y)


def queries():
    d = previous()
    d = {k: v[~d["donor"]] for k, v in d.items()}
    d.update(retrieve(d, d["patient"], read("ibv-bank")))
    hashes = selection()["records"]
    for k, r in development().items():
        if not r["36"]["adaptive"]["calls"][0]:
            continue
        if k in hashes:
            _, row, _ = fresh(k, hashes[k])
        else:
            ix = d["patient"] == k
            row = {n: v[ix] for n, v in d.items()}
        _, row = residual((row["peaks"], np.ones(len(row["peaks"]), int)), row)
        yield (
            k,
            dict(
                {n: row[n] for n in OLD + ["peaks", "ref36", "ref54"]},
                patient=np.repeat(k, len(row["peaks"])),
            ),
        )


def dataset():
    with np.load(DATA) as f:
        d = dict(f)
    if d.pop("stamp").item() != stamp():
        raise ValueError("Stale pause cache")
    return d


if __name__ == "__main__":
    rows = []
    with ProcessPoolExecutor(2) as pool:
        for i, row in enumerate(pool.map(build, queries()), 1):
            rows.append(row)
            if i % 40 == 0:
                print(i, flush=True)
    for k, r in transfer().items():
        row, raw = native_row((k, r))
        p, pred, t, y = raw
        for tol in (36, 54):
            np.testing.assert_equal(
                measure(p, t, y, tol, pred)["cm"],
                read("ibv-transfer")["records"][k][str(tol)]["adaptive"],
            )
        rows.append(row)
    np.savez(DATA, **{n: np.concatenate([r[n] for r in rows]) for n in rows[0]}, stamp=stamp())
