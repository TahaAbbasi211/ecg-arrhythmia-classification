"""Cache candidate grids only after running the frozen CLD comparator."""

import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import tempfile
import numpy as np
from scripts.cld_report import prior, read, digest
from scripts.cld_cache import prepare
from scripts.cld_data import development
from scripts.avd_reserve import FIRST, SECOND, NCV, held
from scripts.ncv_cache import signal
from scripts.rsn_metrics import align, annotated
from src.cld import policy
from src.avd_features import candidates
from src.research import REPORT

CACHE = Path(tempfile.gettempdir()) / "biovanta-avd"


def targets():
    return {k: r for path in (FIRST, SECOND) for k, r in json.loads(path.read_text())["records"].items()}


def stamp():
    paths = [
        Path("src/avd_features.py"),
        Path("scripts/avd_cache.py"),
        Path("src/cld.py"),
        REPORT / "cld-frozen.json",
    ]
    return ":".join(digest(p) for p in paths)


def reference(peaks, t, y, tol):
    ref = align(peaks, t, y, tol)
    ref[(ref == 5) & ~annotated(peaks, t)] = 7
    return ref


def build(item):
    k, r = item
    d = prior(k, r)
    p, pred = d["p"], d["pred"]
    (_, q), _, _ = policy((p, pred), d["peaks"], d["x"], d["ok"], k, read("cld-frozen"))
    record = r or json.loads(NCV.read_text())["records"].get(k)
    peaks, types, x = candidates(*signal(k, record), p, q)
    t, y = d["t"], d["y"]
    # New peaks are spaced strictly over 300 ms from the prior timeline.
    # Label them on the expanded timeline to resolve every competing match.
    allp = np.sort(np.r_[p, peaks[types == 5]])
    ix = np.searchsorted(allp, peaks)
    np.testing.assert_equal(allp[ix], peaks)
    refs = {f"ref{tol}": reference(allp, t, y, tol)[ix] for tol in (36, 54)}
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(
        CACHE / f"{k}.npz", p=p, q=q, t=t, y=y, peaks=peaks, types=types, x=x, stamp=stamp(), **refs
    )
    return k


def load(k):
    with np.load(CACHE / f"{k}.npz") as f:
        d = dict(f)
    if d.pop("stamp").item() != stamp():
        raise ValueError("Stale feature cache")
    return d


def cache(records):
    with ProcessPoolExecutor(4) as pool:
        for i, job in enumerate(as_completed([pool.submit(build, item) for item in records.items()]), 1):
            k = job.result()
            if i % 25 == 0 or i == len(records):
                print(i, k, flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--held", action="store_true")
    args = parser.parse_args()
    if args.held:
        records = held()
        prepare(records)
        cache(records)
    else:
        cache(targets())
        cache(development())
