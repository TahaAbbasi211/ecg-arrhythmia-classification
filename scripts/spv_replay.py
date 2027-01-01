"""Blind replay for changed patients and independent patients with residual errors."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scripts.spv_review import infer, read
from scripts.spv_train import split, digest
from scripts.spv_cache import load, waveform
from src.research import REPORT, RUN, save


def replay(item):
    import torch
    from threadpoolctl import threadpool_limits

    k, r = item
    torch.set_num_threads(1)
    with threadpool_limits(1):
        if r is None:
            with np.load(RUN / f"cpt-{k}.npz") as f:
                signal, fs = f["x"], float(f["fs"])
        else:
            signal, fs = waveform(r)
        p, before, after, details, views = infer(signal, fs, "icentia-" + k)
    d = load(k)
    np.testing.assert_equal(p, d["p"])
    np.testing.assert_equal(before, d["pred"])
    for mode, (x, ok) in views.items():
        np.testing.assert_equal(ok, d[mode + "_ok"])
        np.testing.assert_allclose(x, d[mode], atol=1e-8)
    return dict(peaks=len(p), scored=details["eligible"].sum(), changes=p[after != before])


if __name__ == "__main__":
    _, held = split()
    cases = read("spv-results")["cases"]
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
    files = [Path("scripts/spv_review.py"), Path("scripts/spv_replay.py"), REPORT / "spv-results.json"]
    save(
        REPORT / "spv-replay.json", dict(records=rows, sources={p.as_posix(): digest(p) for p in files})
    )
