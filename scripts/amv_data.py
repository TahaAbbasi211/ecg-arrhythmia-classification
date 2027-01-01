"""Reserve unused native patients and cache unannotated upstream predictions."""

import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from scripts.apv_native import build as predict
from scripts.nqr_guard import FILE as LAST, EXTRA, POOLS, initial, relative, verify_split, read
from src.research import save

FILE = Path("configs/amv.json")


def development():
    groups = verify_split(read("nqr-frozen"))
    records = groups["development"] | groups["fresh"]
    for path in (EXTRA, LAST):
        records.update(json.loads(path.read_text())["records"])
    return records


def select():
    cfg = read("nqr-frozen")
    groups = verify_split(cfg)
    used = set().union(
        *groups.values(),
        *read("bcm-results")["records"].values(),
        cfg["model"]["patients"],
        read("lav-bank")["patient"],
    )
    seen = {r["hashes"]["dat"] for g in groups.values() for r in g.values()}
    extra = json.loads(EXTRA.read_text())["records"] | json.loads(LAST.read_text())["records"]
    used.update(extra)
    seen.update(r["hashes"]["dat"] for r in extra.values())
    available = {}
    for path in POOLS:
        pool = json.loads(path.read_text())
        for k, r in pool["records"].items():
            if k not in used and r["dat"] not in seen and not pool["yield"][k]["sparse"]:
                available[k] = dict(segment=relative(k), hashes=r)
                seen.add(r["dat"])
    counts = initial()["counts"]
    roles = {}
    for role, n in (("mixed", 24), ("ventricular", 28), ("control", 8)):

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


if __name__ == "__main__":
    data = select()
    if FILE.exists() and data != json.loads(FILE.read_text()):
        raise ValueError("Changed holdout")
    save(FILE, data)
    with ProcessPoolExecutor(4) as pool:
        jobs = {pool.submit(predict, item): item[0] for item in data["records"].items()}
        for i, job in enumerate(as_completed(jobs), 1):
            print(i, job.result(), flush=True)
