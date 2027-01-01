"""Recompute the preceding grid and all new decisions from the single cached physical lead."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scripts.hbm_review import infer, policy, read
from scripts.hbm_train import split, digest
from src.research import REPORT, RUN, save


def replay(k):
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(1)
    with np.load(RUN / f"cpt-{k}.npz") as raw, threadpool_limits(1):
        p, before, after, details = infer(raw["x"], float(raw["fs"]), "icentia-" + k)
    with np.load(RUN / f"hbm-{k}.npz") as f:
        np.testing.assert_equal(p, f["p"])
        np.testing.assert_equal(before, f["pred"])
        (_, expected), info = policy(
            (p, before),
            f["peaks"],
            f["x"],
            f["ok"] & f["multi_ok"],
            f["multi"],
            read("hbm-frozen")["multi"],
        )
    np.testing.assert_equal(after, expected)
    for n in details:
        np.testing.assert_allclose(details[n], info[n], atol=1e-8)
    return dict(peaks=len(p), scored=int(info["eligible"].sum()), changes=p[after != before])


if __name__ == "__main__":
    _, held = split()
    cases = read("hbm-results")["cases"]
    keys = [
        k
        for k, r in cases.items()
        if r["changes"] or (k in held and (r["at100"]["errors"] or r["at150"]["errors"]))
    ]
    if not any(k in held for k in keys):

        def candidates(k):
            with np.load(RUN / f"hbm-{k}.npz") as f:
                return len(f["peaks"])

        keys.append(max(held, key=candidates))
    rows = {}
    with ProcessPoolExecutor(4) as pool:
        for k, r in zip(keys, pool.map(replay, keys), strict=True):
            np.testing.assert_equal(r["changes"], cases[k]["changes"])
            rows[k] = r
            print(k, len(r["changes"]), flush=True)
    files = [Path("scripts/hbm_review.py"), Path("scripts/hbm_replay.py"), REPORT / "hbm-results.json"]
    save(
        REPORT / "hbm-replay.json", dict(records=rows, sources={p.as_posix(): digest(p) for p in files})
    )
