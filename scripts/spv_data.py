"""Reserve new Icentia patients and run the preceding HBM comparator without annotations."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import json
import numpy as np
from scripts.hbm_data import FILE as PREVIOUS, initial, prior, selection, relative, fetch, SUMS, check
from scripts.hbm_review import infer
from scripts.ibv_followup import waveform
from src.research import RUN, save

FILE = Path("configs/spv.json")


def reserve():
    used = (
        prior()
        | selection()["records"]
        | {k: r["hashes"] for k, r in json.loads(PREVIOUS.read_text())["records"].items()}
    )
    counts = initial()["counts"]
    roles = {}
    for role, size in (("mixed", 16), ("ventricular", 18), ("control", 6)):

        def priority(k):
            c = counts[k]
            if role == "control":
                return c["S"] if not c["V"] else 0
            burden = c["V"] - c["pattern"]
            return min(c["S"], burden) if role == "mixed" else burden

        pool = [
            k
            for k, c in counts.items()
            if k not in used and k not in roles and c["N"] >= 100 and priority(k) > 0
        ]
        if len(pool) < size:
            raise ValueError("Insufficient independent candidates")
        for k in sorted(pool, key=lambda k: (-priority(k), k))[:size]:
            roles[k] = role
    names = {relative(k) + "." + ext: (k, ext) for k in roles for ext in ("hea", "dat", "atr")}
    records = {k: dict(segment=relative(k), hashes={}) for k in roles}
    with fetch("SHA256SUMS.txt", SUMS).open() as stream:
        for line in stream:
            if "_s00." in line:
                h, name = line.split()
                if name in names:
                    k, ext = names[name]
                    records[k]["hashes"][ext] = h
    seen = {r["dat"] for r in used.values()}
    if len({r["hashes"]["dat"] for r in records.values()} - seen) != len(records):
        raise ValueError("Repeated signal")
    return dict(records=records, roles=roles)


def baseline(item):
    import torch
    from threadpoolctl import threadpool_limits

    k, r = item
    torch.set_num_threads(1)
    with threadpool_limits(1):
        p, _, pred, _ = infer(*waveform(r), "icentia-" + k)
    np.savez(RUN / f"spv-prior-{k}.npz", p=p, pred=pred, signal=r["hashes"]["dat"])
    return k


if __name__ == "__main__":
    data = reserve()
    with ThreadPoolExecutor(6) as pool:
        data["screen"] = dict(pool.map(check, data["records"].items()))
    if FILE.exists() and json.loads(FILE.read_text()) != data:
        raise ValueError("Reservation changed")
    save(FILE, data)
    jobs = [(k, r) for k, r in data["records"].items() if not data["screen"][k]["sparse"]]
    with ProcessPoolExecutor(4) as pool:
        for i, k in enumerate(pool.map(baseline, jobs), 1):
            print(i, k, flush=True)
