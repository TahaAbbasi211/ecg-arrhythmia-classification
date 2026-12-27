"""Generate new paired reader histories with independent tie draws for inference."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import numpy as np
from scripts.cr_report import Cache, inputs
from scripts.dro_report import read
from scripts.gr_report import load_patient
from scripts.gs_trace import paired, CACHE, chunks
from scripts.rc_report import predictor
from scripts.rd_report import cohort, setup
from scripts.rw_report import frozen
from scripts.sp_fetch import FILE
from scripts.verify_assets import digest
from src.research import REPORT

NEW = "ltafdb_holdout"
STREAM = 20


def budgets():
    return dict(frozen()[0]["budgets"], ltafdb_holdout=88)


def records_for(db):
    if db != NEW:
        return inputs(db, setup()[2][2])
    meta = read("sp-ltafdb")
    path = REPORT / "sp-ltafdb.npz"
    records = meta["records"]
    past = read("dc-ltafdb")["records"]
    if (
        len(records) != 28
        or set(records) & set(past)
        or list(records) != list(json.loads(FILE.read_text()))
        or meta["source"] != digest(FILE)
        or meta["sha256"] != sha256(path.read_bytes()).hexdigest()
    ):
        raise ValueError("Invalid holdout archive")
    with np.load(path) as arrays:
        return (
            {k: load_patient(arrays, k, r) for k, r in records.items()},
            np.array([r["cm"] for r in records.values()], int),
        )


def generate(db, lo, hi):
    if db == NEW:
        records, before = records_for(db)
        _, parent, (cr, cb, _) = setup()
        cache = Cache({k: g for k, (g, _) in records.items()}, cb, cr)
        data = cache, predictor(cache, parent["model"]), records, before.sum(0)
    else:
        data = cohort(db)
    t = paired(data, budgets()[db], list(budgets()).index(db), STREAM, lo, hi, random_ties=True)
    path = CACHE / f"{db}-{STREAM}-{lo}.npz"
    np.savez_compressed(path, traces=t)
    print(path, flush=True)


def traces(db, stream):
    parts = []
    for lo, hi in chunks(db):
        with np.load(CACHE / f"{db}-{stream}-{lo}.npz") as f:
            part = f["traces"]
        if part.shape != (2, len(frozen()[0]["scenarios"]), hi - lo, budgets()[db], 5):
            raise ValueError("Invalid trace")
        parts.append(part)
    t = np.concatenate(parts, axis=2)
    if (
        stream != STREAM
        and sha256(t.tobytes()).hexdigest() != read("gs-summary")[str(stream)]["hashes"][db]
    ):
        raise ValueError("Historical replay mismatch")
    return t


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(generate, db, lo, hi) for db in budgets() for lo, hi in chunks(db)]
        for job in jobs:
            job.result()
