"""Recheck the target and independent changes from physical ECG leads."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv
from collections import Counter
import numpy as np
from scripts.npr_review import infer
from scripts.npr_cache import read, signal, groups, REPORT, digest
from scripts.npr_reserve import independent
from src.research import save


def replay(item):
    import torch
    from threadpoolctl import threadpool_limits

    k, r, changes = item
    torch.set_num_threads(1)
    with threadpool_limits(1):
        (p, q), (a, b), pos, _ = infer(*signal(k, r), "icentia-" + k)
    cached = read(k)
    for got, expected in ((p, cached["p"]), (q, cached["q"]), (a, p), (pos, cached["peaks"])):
        np.testing.assert_equal(got, expected)
    want = q.copy()
    for e in changes:
        j = np.searchsorted(p, int(e["peak_360hz"]))
        assert p[j] == int(e["peak_360hz"]) and q[j] == "NSVFX".index(e["before"])
        want[j] = "NSVFX".index(e["after"])
    np.testing.assert_equal(b, want)
    return k, dict(peaks=len(p), changed=p[q != b], labels=b[q != b])


def run():
    path = REPORT / "npr-changes.csv"
    with path.open() as stream:
        events = list(csv.DictReader(stream))
    cases = groups()["target"] | independent()
    keys = set(groups()["target"])
    for before in ("V", "X"):
        eligible = Counter(
            e["patient"]
            for e in events
            if e["sample"] == "held" and e["before"] == before and e["ref100"] not in ("Q", "outside")
        )
        keys.update(k for k, _ in eligible.most_common(2))
    records = {}
    with ProcessPoolExecutor(3) as pool:
        for k, r in pool.map(
            replay, [(k, cases[k], [e for e in events if e["patient"] == k]) for k in sorted(keys)]
        ):
            print(k, len(r["changed"]), flush=True)
            records[k] = r
    files = [
        Path("scripts/npr_replay.py"),
        Path("scripts/npr_review.py"),
        REPORT / "npr-frozen.json",
        path,
    ]
    save(
        REPORT / "npr-replay.json",
        dict(records=records, sources={p.as_posix(): digest(p) for p in files}),
    )


if __name__ == "__main__":
    run()
