"""Descriptive audit of the fixed gates after evaluation, with no cutoff search."""

from pathlib import Path
import numpy as np
from scripts.hba_report import cohorts, settings, cache, group
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.hba_policy import evaluate
from src.research import REPORT, save


def stages(stats, limit):
    point = stats["bayes"] > 0.5
    lower = stats["lower"] > 0.5
    locked = lower & (stats["score"] > limit)
    route = stats["route"]
    if (lower & ~point).any() or not np.array_equal(locked, route == 1):
        raise ValueError("Inconsistent decisions")
    return dict(
        candidates=np.ones(len(point), bool),
        point=point,
        lower=lower,
        locked=locked,
        extra=route == 2,
        review=route == 3,
    )


def coverage(items, expected):
    cfg = settings()[0]
    totals = {}
    recovered = {}
    for item in items:
        person = group(item)
        with np.load(cache(*item)) as f:
            a = dict(f)
        _, stats = evaluate(a, person, cfg)
        y = a["y"][a["idx"]]
        for name, mask in stages(stats, cfg["risk"]["limit"]).items():
            counts = np.bincount(y[mask], minlength=6)
            totals[name] = totals.get(name, 0) + counts
            people = recovered.setdefault(name, set())
            if counts[1]:
                people.add(person)
    full = totals["locked"] + totals["extra"]
    if (
        totals["candidates"].sum() != expected["candidates"]
        or totals["candidates"][1] != expected["candidate_s"]
    ):
        raise ValueError("Different candidate pool")
    for mode, counts in [
        ("no_abstention", totals["point"]),
        ("full", full),
        ("reviewed", full + totals["review"]),
    ]:
        check = np.asarray(expected[mode]["moves"]).copy()
        check[5] += expected[mode]["outside"]
        np.testing.assert_array_equal(check, counts)
    return {k: dict(labels=v, with_s=len(recovered[k])) for k, v in totals.items()}


if __name__ == "__main__":
    groups = read("hba-summary")["groups"]
    data = cohorts()
    paths = [REPORT / "hba-summary.json", Path("scripts/hba_coverage.py")]
    save(
        REPORT / "hba-coverage.json",
        dict(
            columns=["N", "S", "V", "F", "Q", "unmatched"],
            sources={p.as_posix(): digest(p) for p in paths},
            groups={
                k: coverage(data[k], groups[k]["36"])
                for k in ("target", "held", "external", "alternate", "external_S", "external_V")
            },
        ),
    )
