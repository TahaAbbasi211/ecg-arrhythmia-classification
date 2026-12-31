"""Reserve patient-disjoint mixed S/V, ventricular and control records for isolated beat verification."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import json
from pathlib import Path
from scripts.mcg_data import initial, rank, relative, fetch, SUMS, download, prepare
from scripts.mcg_data import prior as earlier, selection as previous
from src.research import save

FILE = Path("configs/ibv.json")


def selection():
    return json.loads(FILE.read_text())


def prior():
    return earlier() | previous()["records"]


def arms():
    used = prior()
    return rank({k: r for k, r in initial()["counts"].items() if k not in used})


def select():
    groups = arms()
    names = {relative(k) + "." + ext: (k, ext) for k in groups for ext in ("hea", "dat", "atr")}
    records = {k: {} for k in groups}
    with fetch("SHA256SUMS.txt", SUMS).open() as stream:
        for line in stream:
            if "_s00." in line:
                digest, name = line.split()
                if name in names:
                    k, ext = names[name]
                    records[k][ext] = digest
    return dict(arms=groups, records=records)


def verify(data):
    past = prior()
    keys = set(data["records"])
    if (
        data["arms"] != arms()
        or keys != set(data["arms"])
        or keys & set(past)
        or set(data.get("yield", keys)) != keys
    ):
        raise ValueError("Invalid patient split")
    seen = {r["dat"] for r in past.values()}
    if len({r["dat"] for r in data["records"].values()} - seen) != len(keys):
        raise ValueError("Repeated waveform")


if __name__ == "__main__":
    data = selection() if FILE.exists() else select()
    verify(data)
    save(FILE, data)
    jobs = {}
    with ThreadPoolExecutor(18) as io, ProcessPoolExecutor(3) as cpu:
        for f in as_completed([io.submit(download, item) for item in data["records"].items()]):
            k = f.result()
            jobs[k] = cpu.submit(prepare, k)
            if len(jobs) % 10 == 0:
                print(len(jobs), flush=True)
        data["yield"] = {k: jobs[k].result() for k in sorted(jobs)}
    save(FILE, data)
    print("Sparse", sum(r["sparse"] for r in data["yield"].values()))
