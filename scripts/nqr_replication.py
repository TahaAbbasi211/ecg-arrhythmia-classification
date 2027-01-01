"""Confirm the pre-existing strict arm on a separate set of unscored s00 patients."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
from scripts.apv_native import build as predict, waveform
from scripts.cpt_cache import build as restore, load
from scripts.nqr_report import verify_split, audit, table, log, summarize
from scripts.bcm_data import initial, relative
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.research import REPORT, save

FILE = Path("configs/nqr-replication.json")
POOLS = [Path(f"configs/{name}.json") for name in ("lav", "arf", "mcg")]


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
    available = {}
    for path in POOLS:
        pool = json.loads(path.read_text())
        for k, r in pool["records"].items():
            if k not in used and r["dat"] not in seen and not pool["yield"][k]["sparse"]:
                available[k] = dict(segment=relative(k), hashes=r)
                seen.add(r["dat"])
    counts = initial()["counts"]
    roles = {}
    for role, n in (("mixed", 16), ("ventricular", 16), ("control", 4)):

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
    return dict(arm="strict", roles=roles, records={k: available[k] for k in roles})


def sources():
    files = [
        *POOLS,
        FILE,
        Path("scripts/nqr_replication.py"),
        Path("scripts/nqr_report.py"),
        REPORT / "nqr-frozen.json",
        REPORT / "nqr-results.json",
    ]
    return {f.as_posix(): digest(f) for f in files}


def evaluate(item, reuse=False):
    k, r = item
    if reuse:
        saved = load(k)
        x, fs = waveform(r)
        np.testing.assert_equal(saved["x"], x)
        np.testing.assert_equal(saved["fs"], fs)
    else:
        predict(item)
        restore(item)
    cfg = read("nqr-frozen")
    cfg["limits"] = np.array(cfg["limits"]) + 0.025
    row = audit(k, cfg)
    ref = initial()["counts"][k]
    for t in ("36", "54"):
        np.testing.assert_equal(row[t]["previous"]["cm"].sum(1)[:3], [ref[c] for c in "NSV"])
        row[t] = {n: row[t][n] for n in ("previous", "adaptive")}
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse", action="store_true", help="Verify and reuse completed signal caches")
    args = parser.parse_args()
    data = select()
    if FILE.exists() and json.loads(FILE.read_text()) != data:
        raise ValueError("Changed replication cohort")
    save(FILE, data)
    records = data["records"]
    with ProcessPoolExecutor(4) as pool:
        jobs = {pool.submit(evaluate, item, args.reuse): item[0] for item in records.items()}
        results = {}
        for future in as_completed(jobs):
            k = jobs[future]
            results[k] = future.result()
            print(len(results), k, flush=True)
    rows = {k: results[k] for k in records}
    save(
        REPORT / "nqr-replication.json",
        dict(sources=sources(), arm="strict", records=rows, summary=summarize(rows)),
    )
    for name, render in (("patients", table), ("events", log)):
        (REPORT / f"nqr-replication-{name}.csv").write_text(
            render({"replication": rows}), encoding="utf8", newline=""
        )
