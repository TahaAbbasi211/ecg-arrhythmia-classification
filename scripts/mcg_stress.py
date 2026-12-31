"""Stress the dependence of corrected records on each residual S peer."""

from pathlib import Path
import numpy as np
from scripts.dro_report import read
from scripts.mcg_cache import dataset
from scripts.verify_assets import digest
from src.mcg import policy
from src.research import REPORT, save


def sources():
    files = [Path("scripts/mcg_stress.py"), REPORT / "mcg-frozen.json", REPORT / "mcg-results.json"]
    return {f.as_posix(): digest(f) for f in files}


def omit(d, frozen):
    peaks = d["peaks"]
    n = len(peaks)

    def selected(keep):
        grid = (peaks[keep], np.ones(keep.sum(), int))
        sample = {k: a[keep] for k, a in d.items()}
        return policy(grid, sample, frozen)[0]["adaptive"][1] == 2

    all_indices = np.arange(n)
    original = selected(all_indices >= 0)
    hits = np.zeros(n, int)
    for i in all_indices:
        keep = all_indices != i
        hits[keep] += selected(keep)
    return dict(
        calls=n,
        opportunities=n - 1,
        changed=peaks[original],
        retained=hits[original],
        additional=peaks[(hits > 0) & ~original],
    )


if __name__ == "__main__":
    d = dataset()
    frozen = read("mcg-frozen")
    records = {}
    for k, r in read("mcg-results")["records"]["development"].items():
        if r["events"]:
            ix = d["patient"] == k
            row = omit({n: v[ix] for n, v in d.items()}, frozen)
            np.testing.assert_equal(row["changed"], [e[0] for e in r["events"]])
            records[k] = row
    save(REPORT / "mcg-stress.json", dict(sources=sources(), records=records))
