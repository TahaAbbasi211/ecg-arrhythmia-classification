"""Confirm the additional supported-route margin on further patient IDs."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import json
from scripts.amv_data import (
    FILE as FIRST,
    LAST,
    EXTRA,
    POOLS,
    initial,
    relative,
    verify_split,
    read,
    predict,
)
from scripts.amv_held import prepare
from src.amv import ROUTES
from src.research import save

FILE = Path("configs/amv-confirmation.json")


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
    extra.update(json.loads(FIRST.read_text())["records"])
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
    for role, n in (("mixed", 8), ("ventricular", 20), ("control", 4)):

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
    return dict(
        limits=[0.0, 0.0, 0.15, 0.0],
        routes=list(ROUTES),
        roles=roles,
        records={k: available[k] for k in roles},
    )


def build(item):
    predict(item)
    return prepare(item)


if __name__ == "__main__":
    data = select()
    if data != json.loads(FILE.read_text()):
        raise ValueError("Changed confirmation cohort or thresholds")
    with ProcessPoolExecutor(4) as pool:
        jobs = [pool.submit(build, item) for item in data["records"].items()]
        for i, job in enumerate(as_completed(jobs), 1):
            print(i, job.result(), flush=True)
