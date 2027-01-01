"""Exercise the guarded review command directly on the three targets and the S failure case."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scripts.apv_native import waveform
from scripts.nqr_guard_review import review
from scripts.nqr_cache import TARGETS, development
from scripts.nqr_replication import FILE
from scripts.nqr_guard import allowed
from scripts.nqr_strict import groups
from scripts.verify_assets import digest
from src.research import REPORT, save
import json

CASES = (*TARGETS, "p04795")


def sources():
    files = [Path(f"scripts/nqr_{k}.py") for k in ("guard_review", "review", "guard_replay")]
    files.extend([REPORT / "nqr-strict.json", Path("src/nqr_guard.py")])
    return {f.as_posix(): digest(f) for f in files}


def evaluate(k):
    from threadpoolctl import threadpool_limits
    import torch

    torch.set_num_threads(1)
    records = development() | json.loads(FILE.read_text())["records"]
    x, fs = waveform(records[k])
    with threadpool_limits(1):
        output = list(review(x, fs, "icentia-" + k))
    return dict(
        peaks=len(output),
        changes=[o[0] for o in output if o[1] != o[-1]],
        withheld=[o[0] for o in output if o[-2]],
    )


if __name__ == "__main__":
    prior = {k: r for g in groups().values() for k, r in g.items()}
    with ProcessPoolExecutor(2) as pool:
        rows = dict(zip(CASES, pool.map(evaluate, CASES), strict=True))
    for k, r in rows.items():
        events = prior[k]["events"]
        np.testing.assert_equal(r["changes"], [e[0] for e in events if allowed(e)])
        np.testing.assert_equal(r["withheld"], [e[0] for e in events if not allowed(e)])
    save(REPORT / "nqr-guard-replay.json", dict(sources=sources(), records=rows))
