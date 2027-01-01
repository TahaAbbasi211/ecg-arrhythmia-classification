"""Recheck decisions from the physical lead for all changed patients and targets."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scripts.amv_review import review, LABELS, read
from scripts.amv_cache import load, TARGETS
from scripts.amv_freeze import split
from scripts.apv_native import waveform
from scripts.verify_assets import digest
from src.research import REPORT, save


def replay(item):
    import torch
    from threadpoolctl import threadpool_limits

    k, r = item
    torch.set_num_threads(1)
    with threadpool_limits(1):
        output = list(review(*waveform(r), "icentia-" + k))
    data = load(k)
    np.testing.assert_equal([o[0] for o in output], data["p"])
    np.testing.assert_equal([o[1] for o in output], [LABELS[c] for c in data["pred"]])
    return dict(peaks=len(output), changes=[o[0] for o in output if o[1] != o[-1]])


if __name__ == "__main__":
    old, new = split()
    data = old | new
    records = read("amv-results")["records"]
    cases = {
        k: r["changes"]
        for group in records.values()
        for k, r in group.items()
        if r["changes"] or k in TARGETS
    }
    with ProcessPoolExecutor(4) as pool:
        rows = {}
        for k, r in zip(cases, pool.map(replay, [(k, data[k]) for k in cases]), strict=True):
            np.testing.assert_equal(r["changes"], cases[k])
            rows[k] = r
            print(k, len(r["changes"]), flush=True)
    files = [
        Path("scripts/amv_review.py"),
        Path("scripts/nqr_review.py"),
        Path("scripts/amv_replay.py"),
        REPORT / "amv-results.json",
    ]
    save(
        REPORT / "amv-replay.json", dict(records=rows, sources={f.as_posix(): digest(f) for f in files})
    )
