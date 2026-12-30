"""Evaluate the unchanged consensus rule on a separate high S and V burden screen."""

from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path
import json
import wfdb
from scripts.mvr_data import relative, fetch, SUMS, download
from scripts.msv_data import selection, previous
from scripts.msv_repeat import cohort, prepare
from scripts.msv_report import report, score, table
from scripts.verify_assets import digest
from src.msv_consensus import consensus
from src.research import REPORT, save

FILE = Path("configs/msv-joint.json")


def joint():
    return json.loads(FILE.read_text())


def prior():
    return {**previous(), **selection()["records"], **cohort()["records"]}


def rank(counts):
    eligible = (k for k in counts if min(counts[k].values()) > 0)
    return sorted(eligible, key=lambda k: (-min(counts[k].values()), k))[:80]


def select():
    hashes = {}
    with fetch("SHA256SUMS.txt", SUMS).open() as stream:
        for line in stream:
            h, name = line.split()
            if name.startswith("p05/"):
                break
            if "_s00." in name:
                hashes[name] = h
    seen = {r["dat"] for r in prior().values()}
    pool = {}
    for i in range(4640, 5000):
        k = f"p{i:05}"
        row = {e: hashes.get(relative(k) + "." + e) for e in ("dat", "hea", "atr")}
        if all(row.values()) and row["dat"] not in seen:
            pool[k] = row
            seen.add(row["dat"])

    def count(k):
        a = fetch(relative(k) + ".atr", pool[k]["atr"])
        symbols = wfdb.rdann(str(a.with_suffix("")), "atr").symbol
        return {s: symbols.count(s) for s in ("S", "V")}

    with ThreadPoolExecutor(8) as io:
        counts = dict(zip(pool, io.map(count, pool), strict=True))
    keys = rank(counts)
    if not keys:
        raise ValueError("No recordings with both S and V")
    return dict(counts=counts, records={k: pool[k] for k in keys})


def sources():
    files = [
        FILE,
        Path("scripts/msv_joint.py"),
        REPORT / "msv-followup.json",
        Path("src/msv_consensus.py"),
    ]
    return {f.as_posix(): digest(f) for f in files}


if __name__ == "__main__":
    data = joint() if FILE.exists() else select()
    save(FILE, data)
    jobs = {}
    with ThreadPoolExecutor(8) as io, ProcessPoolExecutor(3) as cpu:
        for k in io.map(download, data["records"].items()):
            jobs[k] = cpu.submit(prepare, k)
            print(len(jobs), flush=True)
        data["yield"] = {k: j.result() for k, j in jobs.items()}
    save(FILE, data)
    rows = {
        k: score(k, data["records"][k], policy=consensus)
        for k, r in data["yield"].items()
        if r["sparse"]
    }
    save(REPORT / "msv-joint.json", dict(sources=sources(), group=report(rows), records=rows))
    (REPORT / "msv-joint.csv").write_text(table(dict(joint=rows)), encoding="utf-8", newline="")
    print("Sparse", len(rows))
