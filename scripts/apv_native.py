"""Cache the preceding native predictions without consuming test beat labels."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
from scripts.ibv_transfer import selection as transfer, native, sources as upstream
from scripts.ibv_followup import FILE as LATER, waveform, fetch
from scripts.ibv_data import selection as first
from scripts.verify_assets import digest
from src.research import RUN, save

FILE = Path("configs/apv-native.json")


def reserve():
    data = json.loads(LATER.read_text())
    excluded = set(transfer()) | {k for k, r in first()["yield"].items() if r["sparse"]}
    counts = {k: data["counts"][r["segment"]] for k, r in data["records"].items() if k not in excluded}
    roles = {}
    for role, field, size in (("ventricular", "pattern", 16), ("mixed", "S", 4), ("control", "S", 4)):
        keys = [
            k
            for k, r in counts.items()
            if k not in roles and r[field] > 0 and ((r["V"] == 0) == (role == "control"))
        ]
        if len(keys) < size:
            raise ValueError("Insufficient independent native patients")
        for k in sorted(keys, key=lambda k: (-counts[k][field], k))[:size]:
            roles[k] = role
    return dict(roles=roles, records={k: data["records"][k] for k in roles})


def path(k):
    return RUN / f"apv-native-{k}.npz"


def stamp():
    return ":".join(
        [
            *upstream().values(),
            digest(Path("scripts/ibv_transfer.py")),
            digest(Path("scripts/apv_native.py")),
        ]
    )


def cached(k):
    with np.load(path(k)) as f:
        d = dict(f)
    if d.pop("stamp").item() != stamp():
        raise ValueError("Stale native prediction cache")
    return d.pop("p"), d.pop("original"), d.pop("previous"), d


def build(item):
    import torch
    from threadpoolctl import threadpool_limits

    k, r = item
    for ext in ("hea", "dat"):
        fetch(r["segment"] + "." + ext, r["hashes"][ext])
    torch.set_num_threads(1)
    with threadpool_limits(1):
        grids, d = native(*waveform(r), k)
    p, original = grids["previous"]
    np.savez(path(k), p=p, original=original, previous=grids["adaptive"][1], stamp=stamp(), **d)
    return k


if __name__ == "__main__":
    data = reserve()
    save(FILE, data)
    jobs = transfer() | data["records"]
    with ProcessPoolExecutor(3) as pool:
        for i, k in enumerate(pool.map(build, jobs.items()), 1):
            print(i, k, flush=True)
