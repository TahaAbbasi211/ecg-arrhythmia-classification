"""Recheck decisions from the physical lead for all changed patients and targets."""

from concurrent.futures import ProcessPoolExecutor
import argparse
from pathlib import Path
import numpy as np
from scripts.amv_review import review, LABELS, read
from scripts.amv_cache import load, TARGETS
from scripts.amv_final import groups
from scripts.amv_confirmation import FILE
from src.amv import policy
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
    return dict(
        peaks=len(output),
        initial=[o[0] for o in output if o[1] != o[-2]],
        changes=[o[0] for o in output if o[1] != o[-1]],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirmation", action="store_true")
    extra = parser.parse_args().confirmation
    cohort, cfg = groups()
    data = {k: r for g in cohort.values() for k, r in g.items()}
    name = "amv-final" if extra else "amv-results"
    records = read(name)["records"]
    if extra:
        records = {"confirmation": records["confirmation"]}
    cases = {
        k: r["changes"]
        for group in records.values()
        for k, r in group.items()
        if r["changes"] or k in TARGETS or (extra and r["eligible"])
    }
    with ProcessPoolExecutor(4) as pool:
        rows = {}
        for k, r in zip(cases, pool.map(replay, [(k, data[k]) for k in cases]), strict=True):
            d = load(k)
            for label, config in (("initial", read("amv-frozen")), ("changes", cfg)):
                _, info = policy((d["p"], d["pred"]), d["peaks"], d["x"], d["ok"], config)
                np.testing.assert_equal(r[label], d["peaks"][info["active"]])
            np.testing.assert_equal(r["changes" if extra else "initial"], cases[k])
            rows[k] = r
            print(k, len(r["changes"]), flush=True)
    files = [
        Path("scripts/amv_review.py"),
        Path("scripts/nqr_review.py"),
        Path("scripts/amv_replay.py"),
        FILE,
        REPORT / (name + ".json"),
    ]
    save(
        REPORT / ("amv-final-replay.json" if extra else "amv-replay.json"),
        dict(records=rows, sources={f.as_posix(): digest(f) for f in files}),
    )
