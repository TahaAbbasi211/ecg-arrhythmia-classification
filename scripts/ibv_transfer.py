"""Exploratory transfer to non-sparse recordings using the native peak timeline."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
import wfdb
from scripts.ibv_followup import FILE, waveform, fetch, sources as upstream
from scripts.dro_report import read
from scripts.lpr_audit import labels
from scripts.rsn_metrics import measure
from scripts.rsn_baseline import classify
from scripts.verify_assets import digest
from src.ibv import policy
from src.ibv_features import extract
from src.ibv_retrieval import retrieve
from src.msv import scales
from src.rsn import normalize, verify
from src.research import REPORT, save


def selection():
    data = json.loads(FILE.read_text())
    pool = {
        k: data["counts"][r["segment"]]
        for k, r in data["records"].items()
        if not data["yield"][k]["sparse"]
    }
    cases = sorted(pool, key=lambda k: (-pool[k]["pattern"], k))[:8]
    controls = sorted([k for k in pool if not pool[k]["V"]], key=lambda k: (-pool[k]["S"], k))[:4]
    if len(cases + controls) != 12:
        raise ValueError("Insufficient transfer sample")
    return {k: data["records"][k] for k in cases + controls}


def sources():
    files = [
        Path("scripts/ibv_transfer.py"),
        Path("scripts/rsn_baseline.py"),
        Path("src/rsn.py"),
        Path("src/msv.py"),
    ]
    return upstream() | {f.as_posix(): digest(f) for f in files}


def native(x, fs, k):
    p, pred = classify(x, fs, "icentia-" + k)
    clean, veto = normalize(x, fs)
    a = verify(clean, veto, fs, p)
    a.update(scales(clean, fs, p)[0])
    a.update(q=p, call=pred, pre=np.r_[0, np.diff(p) / 360])
    d = extract(x, fs, a, p[pred == 1])
    d.update(retrieve(d, k, read("ibv-bank")))
    return policy((p, pred), d, read("ibv-frozen"))


def evaluate(item):
    import torch
    from threadpoolctl import threadpool_limits

    k, r = item
    torch.set_num_threads(1)
    for ext, h in r["hashes"].items():
        fetch(r["segment"] + "." + ext, h)
    x, fs = waveform(r)
    with threadpool_limits(1):
        grids, d = native(x, fs, k)
    p, before = grids["previous"]
    after = grids["adaptive"][1]
    path = fetch(r["segment"] + ".atr", r["hashes"]["atr"])
    ann = wfdb.rdann(str(path.with_suffix("")), "atr")
    keep = np.flatnonzero(np.asarray(ann.symbol) != "+")
    t = np.rint(ann.sample[keep] * 360 / fs).astype(int)
    y = np.array(["NSVFQ".index(ann.symbol[i]) for i in keep], int)
    result = dict(
        peaks=len(p), calls=int((before == 1).sum()), eligible=int(d["eligible"].sum()), events=[]
    )
    refs = []
    for tol in (36, 54):
        refs.append(labels(p, t, y, tol))
        result[str(tol)] = {
            n: measure(p, t, y, tol, pred)["cm"]
            for n, pred in (("previous", before), ("adaptive", after))
        }
    for i in np.flatnonzero((before != after) | ((before == 1) & ((refs[0] == 2) | (refs[1] == 2)))):
        result["events"].append(
            dict(
                peak=int(p[i]), reference=[int(v[i]) for v in refs], changed=bool(before[i] != after[i])
            )
        )
    return result


if __name__ == "__main__":
    pool = selection()
    print(list(pool), flush=True)
    records = {}
    with ProcessPoolExecutor(3) as cpu:
        for k, r in zip(pool, cpu.map(evaluate, pool.items()), strict=True):
            records[k] = r
            print(k, r["calls"], len(r["events"]), r["eligible"], flush=True)
    save(REPORT / "ibv-transfer.json", dict(sources=sources(), records=records))
