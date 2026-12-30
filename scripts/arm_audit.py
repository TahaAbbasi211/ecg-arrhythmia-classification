"""Rematch complete held timelines and explain remaining scored false S."""

from pathlib import Path
import numpy as np
from scripts.acp_cache import cache
from scripts.dro_report import read
from scripts.lpr_audit import labels
from scripts.rsn_metrics import measure, reference
from scripts.verify_assets import digest
from src.arm import policy
from src.research import REPORT, save


def audit(k, row, threshold):
    with np.load(cache(k)) as f:
        a = dict(f)
    grids, d = policy(a, threshold)
    t, y = reference(k)
    ix = a["query"]
    p, pred = grids["adaptive"]
    result = {}
    for tol in (36, 54):
        key = str(tol)
        for name in ("previous", "adaptive"):
            peaks, calls = grids[name]
            np.testing.assert_array_equal(measure(peaks, t, y, tol, calls)["cm"], row[key][name]["cm"])
        truth = labels(p, t, y, tol)[ix]
        false = (pred[ix] == 1) & (truth != 4) & (truth != 1)
        reason = np.select(
            [d["protected"], d["timing"], d["eligible"], d["borderline"], a["coverage"] < 12],
            ["protected", "few_flags", "below_threshold", "morphology", "insufficient_rr"],
            default="rhythm",
        )
        names, counts = np.unique(reason[false], return_counts=True)
        result[key] = dict(zip(names, counts, strict=True))
    return result


if __name__ == "__main__":
    primary = read("arm-results")["records"]
    rep = read("arm-replication")["records"]
    threshold = read("arm-frozen")["threshold"]
    rows = {k: r for k, r in primary["development"].items() if r["events"]} | primary["held"] | rep
    paths = [Path("scripts/arm_audit.py"), REPORT / "arm-results.json", REPORT / "arm-replication.json"]
    save(
        REPORT / "arm-audit.json",
        dict(
            sources={p.as_posix(): digest(p) for p in paths},
            remaining={k: audit(k, r, threshold) for k, r in rows.items()},
        ),
    )
