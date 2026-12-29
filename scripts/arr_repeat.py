"""Additional challenge for the follow-up policy, separate IDs and waveforms."""

from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
import wfdb
from scripts.arr_data import previous, manifest, check, download, fetch, SUMS, relative
from scripts.arr_cache import cache
from scripts.rsn_baseline import load, classify
from scripts.rsn_candidates import candidates
from src.arr import features
from src.research import save

FILE = Path("configs/arr-repeat.json")


def cohort():
    return json.loads(FILE.read_text())


def select():
    hashes = {}
    with fetch("SHA256SUMS.txt", SUMS).open() as stream:
        for line in stream:
            h, name = line.split()
            if name.startswith("p02/"):
                break
            if "_s00." in name:
                hashes[name] = h
    seen = {r["dat"] for r in {**previous(), **manifest()["records"]}.values()}
    pool = {}
    for i in range(1220, 1460):
        k = f"p{i:05}"
        row = {e: hashes.get(relative(k) + "." + e) for e in ("dat", "hea", "atr")}
        if all(row.values()) and row["dat"] not in seen:
            pool[k] = row
            seen.add(row["dat"])

    def count(k):
        a = fetch(relative(k) + ".atr", pool[k]["atr"])
        return wfdb.rdann(str(a.with_suffix("")), "atr").symbol.count("S")

    with ThreadPoolExecutor(6) as io:
        counts = dict(zip(pool, io.map(count, pool), strict=True))
    keys = sorted(counts, key=lambda k: (-counts[k], k))[:60]
    if len(keys) != 60 or not counts[keys[-1]]:
        raise ValueError("Insufficient independent waveforms")
    return dict(counts=counts, records={k: pool[k] for k in keys})


def extract(k):
    r = check(k)
    if r["sparse"]:
        import torch
        from threadpoolctl import threadpool_limits

        torch.set_num_threads(1)
        with threadpool_limits(1):
            signal, fs = load(k)
            p, pred = classify(signal, fs, "icentia-" + k)
            a = dict(p=p, pred=pred, **candidates(signal, fs, "icentia-" + k, p))
            p, labels, idx, x = features(signal, fs, a)
            np.savez(cache(k), p=p, labels=labels, idx=idx, x=x, role="confirmation")
    return r


if __name__ == "__main__":
    data = cohort() if FILE.exists() else select()
    save(FILE, data)
    jobs = {}
    with ThreadPoolExecutor(6) as io, ProcessPoolExecutor(3) as cpu:
        for k in io.map(download, data["records"].items()):
            jobs[k] = cpu.submit(extract, k)
            print(k, flush=True)
        data["yield"] = {k: j.result() for k, j in jobs.items()}
    save(FILE, data)
    print([k for k, r in data["yield"].items() if r["sparse"]])
