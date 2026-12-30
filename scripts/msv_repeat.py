"""Evaluate lower-burden recordings excluded by the first multiscale screen."""

from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path
import json
from scripts.mvr_data import relative, fetch, SUMS, download
from scripts.mvr_repeat import build
from scripts.msv_cache import build as features
from scripts.msv_data import selection
from src.research import save

FILE = Path("configs/msv-repeat.json")


def cohort():
    return json.loads(FILE.read_text())


def rank(first):
    counts = first["counts"]
    arms = {}
    for c, n in (("V", 80), ("S", 32)):
        keys = sorted(set(counts) - set(first["records"]) - set(arms), key=lambda k: (-counts[k][c], k))[
            :n
        ]
        if len(keys) != n or not counts[keys[-1]][c]:
            raise ValueError("Insufficient independent recordings")
        arms.update(dict.fromkeys(keys, c))
    return arms


def select():
    arms = rank(selection())
    hashes = {}
    with fetch("SHA256SUMS.txt", SUMS).open() as stream:
        for line in stream:
            h, name = line.split()
            if name.startswith("p05/"):
                break
            if "_s00." in name:
                hashes[name] = h
    return dict(
        arms=arms,
        records={k: {e: hashes[relative(k) + "." + e] for e in ("dat", "hea", "atr")} for k in arms},
    )


def prepare(k):
    row = build(k)
    if row["sparse"]:
        features(k)
    return row


if __name__ == "__main__":
    data = cohort() if FILE.exists() else select()
    save(FILE, data)
    jobs = {}
    with ThreadPoolExecutor(8) as io, ProcessPoolExecutor(3) as cpu:
        for k in io.map(download, data["records"].items()):
            jobs[k] = cpu.submit(prepare, k)
            print(len(jobs), flush=True)
        data["yield"] = {k: j.result() for k, j in jobs.items()}
    save(FILE, data)
    print("Sparse", sum(r["sparse"] for r in data["yield"].values()))
