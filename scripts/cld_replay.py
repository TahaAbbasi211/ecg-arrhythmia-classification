"""Independently replay physical leads for every change and every new V-to-S error."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
from scripts.cld_review import infer, read
from scripts.cld_held import split
from scripts.cld_report import prior, digest
from scripts.ncv_cache import signal
from scripts.ncv_data import FILE
from src.research import REPORT, save
import json


def replay(item):
    import torch
    from threadpoolctl import threadpool_limits

    k, r = item
    record = r or json.loads(FILE.read_text())["records"].get(k)
    torch.set_num_threads(1)
    with threadpool_limits(1):
        p, before, after, info, _ = infer(*signal(k, record), "icentia-" + k)
    d = prior(k, r)
    np.testing.assert_equal(p, d["p"])
    np.testing.assert_equal(before, d["pred"])
    return dict(peaks=len(p), scored=info["eligible"].sum(), changes=p[after != before])


if __name__ == "__main__":
    dev, held = split()
    records = dev | held
    cases = read("cld-results")["cases"]
    keys = sorted(
        k
        for k, r in cases.items()
        if r["changes"] or (k in held and (r["at100"]["errors"] or r["at150"]["errors"]))
    )
    rows = {}
    with ProcessPoolExecutor(4) as pool:
        jobs = {pool.submit(replay, (k, records[k])): k for k in keys}
        for job in as_completed(jobs):
            k = jobs[job]
            r = job.result()
            np.testing.assert_equal(r["changes"], cases[k]["changes"])
            rows[k] = r
            print(k, len(r["changes"]), flush=True)
    files = [Path("scripts/cld_review.py"), Path("scripts/cld_replay.py"), REPORT / "cld-results.json"]
    save(
        REPORT / "cld-replay.json",
        dict(records={k: rows[k] for k in keys}, sources={p.as_posix(): digest(p) for p in files}),
    )
