"""Separate low-S and irregular RR stress screen using the same fixed policy."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
from pathlib import Path
import numpy as np
import wfdb
from scripts.mvr_data import relative, fetch, SUMS, download
from scripts.msv_repeat import prepare
from scripts.psr_cache import build
from scripts.psr_data import selection
from scripts.psr_report import score, report, table
from scripts.verify_assets import digest
from src.psr import context
from src.research import REPORT, save

FILE = Path("configs/psr-challenge.json")


def rank(first, scatter):
    remaining = set(first["counts"]) - set(first["records"])
    if remaining != set(scatter):
        raise ValueError("Invalid challenge pool")
    irregular = sorted(remaining, key=lambda k: (-scatter[k], k))[:40]
    low = sorted(
        (k for k in remaining - set(irregular) if first["counts"][k]["S"]),
        key=lambda k: (-first["counts"][k]["S"], k),
    )[:60]
    if len(low) != 60:
        raise ValueError("Insufficient low-burden records")
    return dict.fromkeys(irregular, "irregular") | dict.fromkeys(low, "low")


def select():
    first = selection()
    hashes = {}
    with fetch("SHA256SUMS.txt", SUMS).open() as stream:
        for line in stream:
            h, name = line.split()
            if name.startswith("p06/"):
                break
            if name.startswith("p05/") and "_s00." in name:
                hashes[name] = h
    scatter = {}
    for k in sorted(set(first["counts"]) - set(first["records"])):
        name = relative(k) + ".atr"
        a = wfdb.rdann(str(fetch(name, hashes[name]).with_suffix("")), "atr")
        t = a.sample[np.isin(a.symbol, ["N", "S", "V"])]
        scatter[k] = float(np.median(context(t)[4, 2:-2])) if len(t) >= 1000 else 0.0
    arms = rank(first, scatter)
    return dict(
        scatter=scatter,
        arms=arms,
        records={k: {e: hashes[relative(k) + "." + e] for e in ("dat", "hea", "atr")} for k in arms},
    )


def cohort():
    return json.loads(FILE.read_text())


def process(k):
    r = prepare(k)
    if r["sparse"]:
        build(k)
    return r


def sources():
    files = [
        FILE,
        Path("scripts/psr_challenge.py"),
        Path("src/psr_policy.py"),
        Path("src/psr.py"),
        Path("scripts/psr_report.py"),
        Path("configs/psr.json"),
    ]
    return {f.as_posix(): digest(f) for f in files}


if __name__ == "__main__":
    data = cohort() if FILE.exists() else select()
    save(FILE, data)
    jobs = {}
    with ThreadPoolExecutor(10) as io, ProcessPoolExecutor(3) as cpu:
        for k in io.map(download, data["records"].items()):
            jobs[k] = cpu.submit(process, k)
            print(len(jobs), flush=True)
        data["yield"] = {k: j.result() for k, j in jobs.items()}
    save(FILE, data)
    rows = {k: score(k, data["records"][k]) for k, r in data["yield"].items() if r["sparse"]}
    save(REPORT / "psr-challenge.json", dict(records=rows, group=report(rows), sources=sources()))
    (REPORT / "psr-challenge.csv").write_text(table(dict(challenge=rows)), encoding="utf-8", newline="")
    print("Sparse", len(rows))
