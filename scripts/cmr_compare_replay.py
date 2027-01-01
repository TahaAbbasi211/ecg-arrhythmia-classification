"""Audit the extra frozen routes directly from native leads for each new change."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv
import numpy as np
from scripts.cmr_review import compare, LABELS, read
from scripts.cmr_extension import groups
from scripts.cmr_cache import cached
from scripts.apv_native import waveform
from scripts.verify_assets import digest
from src.cmr_extension import extend
from src.cmr_strict import strict
from src.research import REPORT, save


def replay(item):
    import torch
    from threadpoolctl import threadpool_limits

    k, r = item
    torch.set_num_threads(1)
    with threadpool_limits(1):
        output = list(compare(*waveform(r), "icentia-" + k))
    data = cached(k)
    inputs = ((data["p"], data["pred"]), data["peaks"], data["x"], data["ok"], read("cmr-frozen"))
    (_, out), details = extend(*inputs, read("cmr-extension"))
    (_, buffered), _ = strict(*inputs)
    np.testing.assert_equal([o[0] for o in output], data["p"])
    for col, pred in [(1, data["pred"]), (3, buffered), (-1, out)]:
        np.testing.assert_equal([o[col] for o in output], [LABELS[c] for c in pred])
    changes = [o[0] for o in output if o[2] != o[-1]]
    np.testing.assert_equal(changes, data["peaks"][details["active"]])
    return dict(peaks=len(output), added=changes, changes=[o[0] for o in output if o[1] != o[-1]])


if __name__ == "__main__":
    past, new = groups()
    with (REPORT / "cmr-added.csv").open(newline="") as stream:
        cases = {e["patient"] for e in csv.DictReader(stream)}
    records = read("cmr-replication")["records"]
    cases.update(k for k, r in records.items() if r["changes"] or r["audit36"]["missed"])
    cases = sorted(cases)
    data = past | new
    with ProcessPoolExecutor(4) as pool:
        rows = {}
        for k, r in zip(cases, pool.map(replay, [(k, data[k]) for k in cases]), strict=True):
            if k in records:
                np.testing.assert_equal(records[k]["changes"], r["changes"])
            rows[k] = r
            print(k, len(r["changes"]), flush=True)
    files = [
        Path("scripts/cmr_compare_replay.py"),
        Path("scripts/cmr_review.py"),
        REPORT / "cmr-replication.json",
        REPORT / "cmr-added.csv",
    ]
    save(
        REPORT / "cmr-compare-replay.json",
        dict(records=rows, sources={f.as_posix(): digest(f) for f in files}),
    )
