"""Recompute the target, original N proposals and independent examples from signal."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scripts.pnm_review import infer, verify
from scripts.pnm_cache import load, signal, held, REPORT, digest
from scripts.pnm_confirm_data import confirmation
from scripts.lqr_replication import replication
from src.research import save


def replay(item):
    import torch
    from threadpoolctl import threadpool_limits

    k, r = item
    torch.set_num_threads(1)
    with threadpool_limits(1):
        (p, q), (a, b), pos, info = infer(*signal(k, r), "icentia-" + k)
    cached = load(k)
    for got, expected in ((p, cached["p"]), (q, cached["q"]), (a, p), (pos, cached["peaks"])):
        np.testing.assert_equal(got, expected)
    (_, calls), expected = verify((p, q), pos, cached["x"])
    np.testing.assert_equal(calls, b)
    np.testing.assert_equal(info["initial"], expected["initial"])
    return k, dict(
        peaks=len(p), changed=p[b != q], restored=p[(b != q) & (b == 0)], initial=pos[info["initial"]]
    )


def run(second):
    if second:
        cases = confirmation()
        changed = []
        for k in cases:
            d = load(k)
            _, info = verify((d["p"], d["q"]), d["peaks"], d["x"])
            changed.append((int(info["initial"].sum()), int(info["active"].sum()), k))
        keys = [k for i, _, k in sorted(changed, reverse=True) if i > 0]
        keys = sorted(set(keys) | {k for _, _, k in sorted(changed, reverse=True)[:3]})
        tag = "pnm-confirmation"
    else:
        cases = held() | replication()
        keys = ["p03890", "p04435", "p08968", "p06882", "p02911", "p03781"]
        tag = "pnm"
    records = {}
    with ProcessPoolExecutor(3) as pool:
        for k, r in pool.map(replay, [(k, cases[k]) for k in keys]):
            print(k, len(r["changed"]), len(r["restored"]), flush=True)
            records[k] = r
    files = [Path("scripts/pnm_replay.py"), Path("scripts/pnm_review.py"), REPORT / "pnm-frozen.json"]
    save(
        REPORT / f"{tag}-replay.json",
        dict(records=records, sources={p.as_posix(): digest(p) for p in files}),
    )


if __name__ == "__main__":
    import sys

    run("--confirmation" in sys.argv)
