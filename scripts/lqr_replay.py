"""Verify the frozen pipeline on physical leads, without supplying reference labels."""

from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import numpy as np
from scripts.lqr_cache import read, signal, REPORT, digest, groups, independent
from scripts.lqr_review import infer
from src.research import save


def replay(item):
    import torch
    from threadpoolctl import threadpool_limits

    k, r = item
    torch.set_num_threads(1)
    with threadpool_limits(1):
        (p, q), (a, b), pos, _, info = infer(*signal(k, r), "icentia-" + k)
    cached = read(k)
    for got, expected in ((p, cached["p"]), (q, cached["q"]), (a[np.searchsorted(a, p)], p)):
        np.testing.assert_equal(got, expected)
    changes = sorted(pos[info["active"]].tolist())
    np.testing.assert_equal(b[np.searchsorted(a, changes)], np.full(len(changes), 2))
    return k, dict(previous=len(p), final=len(a), changes=changes)


if __name__ == "__main__":
    cases = groups()
    new = independent()
    sample = cases["target"] | cases["history"] | new
    with (REPORT / "lqr-changes.csv").open() as stream:
        calls = [e for e in csv.DictReader(stream) if e["arm"] == "combined" and e["patient"] in sample]
    # Include two unchanged held patients even when the policy abstains everywhere.
    changed = {e["patient"] for e in calls}
    keys = sorted(changed | set(sorted(set(new) - changed)[:2]))
    rows = {}
    with ProcessPoolExecutor(3) as pool:
        for k, r in pool.map(replay, [(k, sample[k]) for k in keys]):
            expected = sorted(int(e["peak_360hz"]) for e in calls if e["patient"] == k)
            np.testing.assert_equal(r["changes"], expected)
            rows[k] = r
            print(k, len(expected), flush=True)
    files = [Path("scripts/lqr_replay.py"), REPORT / "lqr-results.json"]
    save(
        REPORT / "lqr-replay.json", dict(records=rows, sources={p.as_posix(): digest(p) for p in files})
    )
