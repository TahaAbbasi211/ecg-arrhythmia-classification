"""Reproduce residual decisions directly from the physical lead on changed and held error cases."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scripts.pic_review import review, LABELS, read
from scripts.pic_cache import residual
from scripts.pic_train import split
from scripts.apv_native import waveform
from scripts.verify_assets import digest
from src.pic import policy
from src.research import REPORT, save


def replay(item):
    import torch
    from threadpoolctl import threadpool_limits

    k, r = item
    torch.set_num_threads(1)
    with threadpool_limits(1):
        output = list(review(*waveform(r), "icentia-" + k))
    d, (p, pred, _, _) = residual(k, read("cmr-frozen"), read("cmr-extension"))
    (_, after), details = policy(
        (p, pred), d["peaks"], d["x"], d["ok"], d["patient"], read("pic-frozen")
    )
    strict = pred.copy()
    strict[np.flatnonzero(pred == 1)[details["strict"]]] = 2
    np.testing.assert_equal([o[0] for o in output], p)
    for col, calls in ((1, pred), (-2, strict), (-1, after)):
        np.testing.assert_equal([o[col] for o in output], [LABELS[c] for c in calls])
    np.testing.assert_allclose(
        [o[-3] for o in output if o[2]], details["margin"][details["eligible"]], atol=1e-8
    )
    return dict(
        peaks=len(p),
        scored=int(details["eligible"].sum()),
        changes=p[pred != after],
        strict=p[pred != strict],
    )


if __name__ == "__main__":
    old, new = split(read("pic-frozen")["model"])
    data = old | new
    records = read("pic-results")["records"]
    cases = {
        k: r["changes"]
        for role, g in records.items()
        for k, r in g.items()
        if r["changes"] or (role == "held" and r["audit36"]["missed"])
    }
    with ProcessPoolExecutor(4) as pool:
        rows = {}
        for k, r in zip(cases, pool.map(replay, [(k, data[k]) for k in cases]), strict=True):
            np.testing.assert_equal(r["changes"], cases[k])
            rows[k] = r
            print(k, len(r["changes"]), flush=True)
    files = [
        Path("scripts/pic_replay.py"),
        Path("scripts/pic_review.py"),
        Path("scripts/cmr_review.py"),
        REPORT / "pic-results.json",
    ]
    save(
        REPORT / "pic-replay.json", dict(records=rows, sources={f.as_posix(): digest(f) for f in files})
    )
