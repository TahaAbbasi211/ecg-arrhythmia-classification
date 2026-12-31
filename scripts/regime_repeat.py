"""Replicate the frozen classifier on unused mixed patients with lower S burden."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
import json
from scripts.regime_data import selection as initial, history, fetch, relative, SUMS, download, prepare
from src.research import save

FILE = Path("configs/regime-repeat.json")


def selection():
    return json.loads(FILE.read_text())


def rank(first):
    remaining = {
        k: r for k, r in first["counts"].items() if k not in first["records"] and 0 < r["S"] <= 12
    }
    arms = {}
    for field, n in (("early", 72), ("irregular", 48)):
        keys = sorted(
            set(remaining) - set(arms), key=lambda k: (-remaining[k][field], -remaining[k]["N"], k)
        )[:n]
        if len(keys) != n or remaining[keys[-1]][field] == 0:
            raise ValueError("Insufficient patients")
        arms.update(dict.fromkeys(keys, field))
    return arms


def select():
    first = initial()
    arms = rank(first)
    hashes = {}
    with fetch("SHA256SUMS.txt", SUMS).open() as stream:
        for line in stream:
            if "_s00." in line:
                h, name = line.split()
                hashes[name] = h
    records = {k: {ext: hashes[relative(k) + "." + ext] for ext in ("dat", "hea", "atr")} for k in arms}
    earlier = history() | first["records"]
    seen = {r["dat"] for r in earlier.values()}
    if set(records) & set(earlier) or len({r["dat"] for r in records.values()} - seen) != len(records):
        raise ValueError("Duplicate patient or waveform")
    return dict(records=records, arms=arms)


if __name__ == "__main__":
    data = selection() if FILE.exists() else select()
    save(FILE, data)
    jobs = {}
    with ThreadPoolExecutor(14) as io, ProcessPoolExecutor(3) as cpu:
        for f in as_completed([io.submit(download, item) for item in data["records"].items()]):
            k = f.result()
            jobs[k] = cpu.submit(prepare, k)
            print(len(jobs), flush=True)
        data["yield"] = {k: jobs[k].result() for k in data["records"]}
    save(FILE, data)
    print("Sparse", sum(r["sparse"] for r in data["yield"].values()))
