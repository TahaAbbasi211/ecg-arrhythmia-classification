"""Fixed-policy replication on unused records with both S and V annotations."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
import json
from scripts.vq_data import selection, relative, fetch, SUMS, history, download, prepare
from scripts.vq_report import evaluate, summarize, log, table, training, sources as reporting
from scripts.verify_assets import digest
from scripts.dro_report import read
from src.research import REPORT, save


FILE = Path("configs/vq-repeat.json")


def rank(data):
    remaining = {
        k: r
        for k, r in data["counts"].items()
        if k not in data["records"] and r["N"] >= 100 and r["V"] >= 10 and r["S"] > 0
    }
    # Favor co-occurrence of both classes over sheer V burden.
    return sorted(remaining, key=lambda k: (-remaining[k]["V"] * remaining[k]["S"], k))[:80]


def select(data):
    keys = rank(data)
    names = {relative(k) + "." + ext: (k, ext) for k in keys for ext in ("hea", "dat", "atr")}
    records = {k: {} for k in keys}
    with fetch("SHA256SUMS.txt", SUMS).open() as stream:
        for line in stream:
            if "_s00." in line:
                h, name = line.split()
                if name in names:
                    k, ext = names[name]
                    records[k][ext] = h
    return dict(records=records)


def verify(data, repeat):
    prior = history() | data["records"]
    records = repeat["records"]
    if len(records) != 80 or set(rank(data)) != set(records) or set(records) & set(prior):
        raise ValueError("Invalid replication split")
    seen = {r["dat"] for r in prior.values()}
    if len({r["dat"] for r in records.values()} - seen) != len(records):
        raise ValueError("Duplicate waveform")
    if "yield" in repeat and set(repeat["yield"]) != set(records):
        raise ValueError("Incomplete screen")


def sources():
    return reporting() | {p.as_posix(): digest(p) for p in (Path("scripts/vq_repeat.py"), FILE)}


def run():
    data = selection()
    repeat = json.loads(FILE.read_text()) if FILE.exists() else select(data)
    verify(data, repeat)
    if read("vq-frozen")["sources"] != training():
        raise ValueError("Changed calibration")
    save(FILE, repeat)
    tasks = {}
    with ThreadPoolExecutor(14) as io, ProcessPoolExecutor(3) as cpu:
        for f in as_completed([io.submit(download, item) for item in repeat["records"].items()]):
            k = f.result()
            tasks[k] = cpu.submit(prepare, k)
            if len(tasks) % 10 == 0:
                print(len(tasks), flush=True)
        repeat["yield"] = {k: tasks[k].result() for k in sorted(tasks)}
    save(FILE, repeat)
    keys = [k for k, r in repeat["yield"].items() if r["sparse"]]
    print("Sparse", len(keys), flush=True)
    rows = {k: evaluate((k, None, repeat["records"][k])) for k in keys}
    save(REPORT / "vq-repeat.json", dict(sources=sources(), records=rows, group=summarize(rows)))
    for name, render in (("events", log), ("patients", table)):
        (REPORT / f"vq-repeat-{name}.csv").write_text(
            render(dict(replication=rows)), encoding="utf8", newline=""
        )


if __name__ == "__main__":
    run()
