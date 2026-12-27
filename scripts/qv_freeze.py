"""Calibrate template safeguards on historical blocks only. Keep the next half hour sealed."""

from itertools import product
from pathlib import Path
import numpy as np
from scripts.dro_report import read
from scripts.pv_cache import cache_file
from scripts.pv_base import HOLD
from scripts.pv_followup import FOLLOW
from scripts.qv_cache import target, keys, PREVIOUS
from scripts.qv_temporal import TEMPORAL, MANIFEST
from scripts.verify_assets import digest
from src.qrs_validation import evidence, exclude
from src.research import REPORT, save


def load(db, key):
    with np.load(target(db, key)) as cache, np.load(cache_file(db, key)) as data:
        np.testing.assert_array_equal(cache["peaks"], data["p"])
        np.testing.assert_array_equal(cache["base"], data["base"])
        return dict(data, q=cache["q"])


def annotated(p, times):
    # Matched beats always count. Use both flanking references to establish
    # coverage for an unmatched peak, avoiding the blank lead-in and long gaps.
    if len(times) < 2:
        return np.zeros(len(p), bool)
    right = np.searchsorted(times, p).clip(1, len(times) - 1)
    return (p >= times[0]) & (p <= times[-1]) & (times[right] - times[right - 1] <= 720)


def historical():
    model = read("pv-risk")["model"]
    samples = []
    for db in PREVIOUS:
        for key in keys(db):
            row = load(db, key)
            p, base, x, q, y, t = [row[k] for k in ("p", "base", "x", "q", "y", "times")]
            e = evidence(p, base, x, q, model)
            name = (HOLD if db == FOLLOW else db) + "-" + key
            keep = e["eligible"]
            samples.append(
                dict(
                    **{k: a[keep] for k, a in e.items()},
                    patient=np.repeat(name, keep.sum()),
                    covered=annotated(p, t)[keep],
                    y=y[keep],
                )
            )
    return {k: np.concatenate([s[k] for s in samples]) for k in samples[0]}


def select(data):
    rows = []
    for rule in product(
        (0.50, 0.65, 0.80, 0.90, 0.95), (0.55, 0.65, 0.75, 0.80, 0.85, 0.90), (0.30, 0.40, 0.50, 0.60)
    ):
        mask = exclude(data, rule)
        hits = mask & data["covered"] & (data["y"] == 5)
        ids, count = np.unique(data["patient"][hits], return_counts=True)
        rows.append(
            dict(
                rule=rule,
                harm=int((mask & (data["y"] != 5)).sum()),
                hits=int(hits.sum()),
                patients=len(ids),
                outside=int(hits.sum() - count.max(initial=0)),
            )
        )
    choices = [r for r in rows if not r["harm"]]
    if not choices:
        raise ValueError("No safe historical choice")
    best = max(
        choices,
        key=lambda r: (
            r["patients"],
            r["outside"],
            r["hits"],
            r["rule"][0],
            -r["rule"][1],
            -r["rule"][2],
        ),
    )
    return dict(best=best, grid=len(rows), feasible=len(choices))


def protocol():
    paths = [
        REPORT / "pv-frozen.json",
        REPORT / "pv-summary.json",
        REPORT / "pv-risk.json",
        MANIFEST,
        Path("src/qrs_validation.py"),
        Path("src/peak_burst.py"),
        Path("src/peak_risk.py"),
    ]
    return dict(
        sources={p.as_posix(): digest(p) for p in paths},
        historical=list(PREVIOUS),
        test=TEMPORAL,
        test_keys=keys(TEMPORAL),
        primary="combined",
        comparisons=["adaptive", "burst", "no_template", "no_timing", "isolated", "strict", "combined"],
        max_gap=720,
        safety="No matched peak exclusion or class recall loss in any record",
        views=["annotated", "near", "full"],
    )


if __name__ == "__main__":
    result = select(historical())
    print(result)
    save(REPORT / "qv-frozen.json", dict(protocol=protocol(), **result))
