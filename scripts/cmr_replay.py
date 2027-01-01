"""Independently replay waveform decisions with no annotation inputs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scripts.apv_native import waveform
from scripts.cmr_review import review, LABELS, read
from scripts.cmr_cache import cached, TARGETS
from scripts.cmr_freeze import split
from scripts.verify_assets import digest
from src.cmr import policy
from src.research import REPORT, save


def replay(item):
    import torch
    from threadpoolctl import threadpool_limits

    k, r = item
    torch.set_num_threads(1)
    with threadpool_limits(1):
        output = list(review(*waveform(r), "icentia-" + k))
    data = cached(k)
    np.testing.assert_equal([o[0] for o in output], data["p"])
    np.testing.assert_equal([o[1] for o in output], [LABELS[c] for c in data["pred"]])
    (_, after), details = policy(
        (data["p"], data["pred"]), data["peaks"], data["x"], data["ok"], read("cmr-frozen")
    )
    np.testing.assert_equal([o[-1] for o in output], [LABELS[c] for c in after])
    margins = [o[5] for o in output if o[2]]
    np.testing.assert_allclose(margins, details["margin"][details["eligible"]], atol=1e-8)
    return dict(
        peaks=len(output), verified=len(margins), changes=[o[0] for o in output if o[1] != o[-1]]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--held", action="store_true")
    held = parser.parse_args().held
    development, fresh = split()
    if held:
        records = read("cmr-results")["records"]["held"]
        cases = {k: fresh[k] for k, r in records.items() if r["audit36"]["missed"] or r["changes"]}
    else:
        cases = {k: development[k] for k in TARGETS}
    with ProcessPoolExecutor(3) as pool:
        rows = {}
        for k, r in zip(cases, pool.map(replay, cases.items()), strict=True):
            if held:
                np.testing.assert_equal(r["changes"], records[k]["changes"])
            rows[k] = r
            print(k, len(r["changes"]), flush=True)
    files = [Path("scripts/cmr_review.py"), Path("scripts/cmr_replay.py"), REPORT / "cmr-frozen.json"]
    suffix = "-held" if held else ""
    save(
        REPORT / f"cmr-replay{suffix}.json",
        dict(records=rows, sources={f.as_posix(): digest(f) for f in files}),
    )
