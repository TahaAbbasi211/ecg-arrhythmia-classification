"""Lock remaining S-positive recordings before testing the local recovery extension."""

from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed
from pathlib import Path
import json
from scripts.lpr_cache import build
from scripts.lpr_data import previous, selection
from scripts.psr_data import selection as first
from scripts.psr_challenge import process
from scripts.mvr_data import relative, fetch, SUMS, download
from src.research import save

FILE = Path("configs/lpr-repeat.json")


def cohort():
    return json.loads(FILE.read_text())


def remaining():
    used = set(previous()) | set(selection()["records"])
    counts = first()["counts"] | selection()["counts"]
    return sorted(k for k, v in counts.items() if v["S"] and k not in used)


def select():
    lookup = {}
    with fetch("SHA256SUMS.txt", SUMS).open() as stream:
        for line in stream:
            h, name = line.split()
            if name.startswith("p06/"):
                break
            if name.startswith("p05/") and "_s00." in name:
                lookup[name] = h
    seen = {r["dat"] for r in (previous() | selection()["records"]).values()}
    records = {}
    for k in remaining():
        row = {ext: lookup[relative(k) + "." + ext] for ext in ("hea", "dat", "atr")}
        if row["dat"] in seen:
            raise ValueError("Duplicate waveform")
        seen.add(row["dat"])
        records[k] = row
    return dict(records=records)


def prepare(k):
    row = process(k)
    if row["sparse"]:
        build(k)
    return row


if __name__ == "__main__":
    data = cohort() if FILE.exists() else select()
    save(FILE, data)
    jobs = {}
    with ThreadPoolExecutor(12) as io, ProcessPoolExecutor(3) as cpu:
        for result in as_completed([io.submit(download, item) for item in data["records"].items()]):
            k = result.result()
            jobs[k] = cpu.submit(prepare, k)
            print(len(jobs), flush=True)
        data["yield"] = {k: jobs[k].result() for k in data["records"]}
    save(FILE, data)
    print("Sparse", sum(v["sparse"] for v in data["yield"].values()))
