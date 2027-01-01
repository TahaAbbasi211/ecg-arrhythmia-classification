"""Reserve a further native comparison before looking at residual errors."""

import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from scripts.amv_confirmation import POOLS, initial, relative, read, build
from scripts.amv_final import groups
from src.research import save

FILE = Path("configs/cmr.json")


def development():
    return {k: r for g in groups()[0].values() for k, r in g.items()}


def reserve(previous, sizes):
    used = set().union(
        previous,
        *read("bcm-results")["records"].values(),
        read("nqr-frozen")["model"]["patients"],
        read("lav-bank")["patient"],
    )
    seen = {r["hashes"]["dat"] for r in previous.values()}
    available = {}
    for path in POOLS:
        pool = json.loads(path.read_text())
        for k, r in pool["records"].items():
            if k not in used and r["dat"] not in seen and not pool["yield"][k]["sparse"]:
                available[k] = dict(segment=relative(k), hashes=r)
                seen.add(r["dat"])
    counts = initial()["counts"]
    roles = {}
    for role, n in zip(("mixed", "ventricular", "control"), sizes, strict=True):

        def priority(k):
            c = counts[k]
            if role == "mixed":
                return min(c["V"], c["S"])
            if role == "control":
                return c["S"] if not c["V"] else 0
            return c["pattern"]

        pool = [k for k in available if k not in roles and priority(k) > 0]
        if len(pool) < n:
            raise ValueError("Insufficient independent patients")
        for k in sorted(pool, key=lambda k: (-priority(k), k))[:n]:
            roles[k] = role
    return dict(roles=roles, records={k: available[k] for k in roles})


def select():
    return reserve(development(), (32, 24, 8))


def prepare(data):
    with ProcessPoolExecutor(4) as pool:
        jobs = [pool.submit(build, item) for item in data["records"].items()]
        for i, job in enumerate(as_completed(jobs), 1):
            print(i, job.result(), flush=True)


if __name__ == "__main__":
    data = select()
    if FILE.exists() and json.loads(FILE.read_text()) != data:
        raise ValueError("Changed reservation")
    save(FILE, data)
    prepare(data)
