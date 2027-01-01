"""Reproduce the full grid from a physical lead without annotation inputs."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scripts.ncv_review import infer, read
from scripts.ncv_train import split, digest
from scripts.ncv_cache import load, signal, comparator
from src.research import REPORT, save


def replay(item):
    import torch
    from threadpoolctl import threadpool_limits

    k, r = item
    torch.set_num_threads(1)
    with threadpool_limits(1):
        p, before, after, details, x, ok = infer(*signal(k, r), "icentia-" + k)
    a, previous, _ = comparator(k)
    d = load(k)
    np.testing.assert_equal(p, a["p"])
    np.testing.assert_equal(before, previous)
    np.testing.assert_equal(ok, d["ok"])
    np.testing.assert_allclose(x, d["x"], atol=1e-8)
    return dict(peaks=len(p), scored=details["eligible"].sum(), changes=p[after != before])


if __name__ == "__main__":
    _, held = split()
    cases = read("ncv-results")["cases"]
    keys = [
        k
        for k, r in cases.items()
        if r["changes"] or (k in held and (r["at100"]["errors"] or r["at150"]["errors"]))
    ]
    if not any(k in held for k in keys):
        keys.append(max(held, key=lambda k: len(load(k)["peaks"])))
    rows = {}
    with ProcessPoolExecutor(4) as pool:
        for k, r in zip(keys, pool.map(replay, [(k, held.get(k)) for k in keys]), strict=True):
            np.testing.assert_equal(r["changes"], cases[k]["changes"])
            rows[k] = r
            print(k, len(r["changes"]), flush=True)
    files = [Path("scripts/ncv_review.py"), Path("scripts/ncv_replay.py"), REPORT / "ncv-results.json"]
    save(
        REPORT / "ncv-replay.json", dict(records=rows, sources={p.as_posix(): digest(p) for p in files})
    )
