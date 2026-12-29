"""Lock unused S- and V-enriched Icentia s00 records before rescue scoring."""

import argparse
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
import wfdb
from scripts.arr_data import previous, manifest, check, download, fetch, SUMS, relative
from scripts.arr_repeat import cohort
from scripts.rsn_baseline import load, classify
from scripts.rsn_candidates import candidates
from src.research import save, RUN

FILE = Path("configs/mvr.json")
EXTRA = Path("configs/mvr-consecutive.json")


def historical():
    return {**previous(), **manifest()["records"], **cohort()["records"]}


def selection(consecutive=False):
    return json.loads((EXTRA if consecutive else FILE).read_text())


def arms(counts):
    chosen = {}
    for c in ("V", "S"):
        keys = sorted(
            (k for k, v in counts.items() if k not in chosen and v[c]), key=lambda k: (-counts[k][c], k)
        )[:60]
        if len(keys) != 60:
            raise ValueError("Insufficient independent waveforms")
        chosen.update(dict.fromkeys(keys, c))
    return chosen


def select(consecutive=False):
    hashes = {}
    with fetch("SHA256SUMS.txt", SUMS).open() as stream:
        for line in stream:
            h, name = line.split()
            if name.startswith("p03/"):
                break
            if "_s00." in name:
                hashes[name] = h
    seen = {r["dat"] for r in historical().values()}
    if consecutive:
        seen.update(r["dat"] for r in selection()["records"].values())
    pool = {}
    for i in range(1940, 2020) if consecutive else range(1460, 1940):
        k = f"p{i:05}"
        row = {e: hashes.get(relative(k) + "." + e) for e in ("dat", "hea", "atr")}
        if all(row.values()) and row["dat"] not in seen:
            pool[k] = row
            seen.add(row["dat"])
    if consecutive:
        if len(pool) != 80:
            raise ValueError("Incomplete independent consecutive cohort")
        return dict(records=pool)

    def count(k):
        a = fetch(relative(k) + ".atr", pool[k]["atr"])
        symbols = wfdb.rdann(str(a.with_suffix("")), "atr").symbol
        return {s: symbols.count(s) for s in ("S", "V")}

    with ThreadPoolExecutor(6) as io:
        counts = dict(zip(pool, io.map(count, pool), strict=True))
    chosen = arms(counts)
    return dict(counts=counts, arms=chosen, records={k: pool[k] for k in chosen})


def gridfile(k):
    return RUN / f"mvr-grid-{k}.npz"


def raw_grid(signal, fs, person):
    p, pred = classify(signal, fs, person)
    return dict(p=p, pred=pred, **candidates(signal, fs, person, p))


def restore(k):
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(1)
    with threadpool_limits(1):
        a = raw_grid(*load(k), "icentia-" + k)
        np.savez(gridfile(k), **a)


def extract(k):
    r = check(k)
    if r["sparse"]:
        restore(k)
    return r


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--consecutive", action="store_true")
    mode = parser.parse_args().consecutive
    RUN.mkdir(exist_ok=True)
    dest = EXTRA if mode else FILE
    data = selection(mode) if dest.exists() else select(mode)
    save(dest, data)
    jobs = {}
    with ThreadPoolExecutor(6) as io, ProcessPoolExecutor(3) as cpu:
        for k in io.map(download, data["records"].items()):
            jobs[k] = cpu.submit(extract, k)
            print(k, flush=True)
        data["yield"] = {k: j.result() for k, j in jobs.items()}
    save(dest, data)
    print([k for k, r in data["yield"].items() if r["sparse"]])
