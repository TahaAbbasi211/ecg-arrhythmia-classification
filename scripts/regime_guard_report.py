"""Re-score recorded events with stricter limits without reselecting any peaks."""

from pathlib import Path
import numpy as np
from scripts.dro_report import read
from scripts.regime_guard import sources as guard_sources
from scripts.regime_report import log, table, summarize
from scripts.verify_assets import digest
from src.regime import FIELDS
from src.research import REPORT, save


def sources():
    paths = [
        Path("scripts/regime_guard_report.py"),
        Path("scripts/regime_review.py"),
        REPORT / "regime-results.json",
        REPORT / "regime-repeat.json",
        REPORT / "regime-guard.json",
    ]
    return {p.as_posix(): digest(p) for p in paths}


def guarded(record, limits):
    keep = []
    review = []
    for event in record["events"]:
        d = dict(zip(FIELDS, event[3:], strict=True))
        route = int(d["regime"]) + 3 * int(record["candidates"] <= 12)
        limit = limits[route] - d["shift"]
        if limit + 1e-12 < d["threshold"]:
            raise ValueError("Expected stricter guard")
        event = event.copy()
        event[3 + FIELDS.index("threshold")] = limit
        (keep if d["score"] > limit else review).append(event)
    result = dict(
        candidates=record["candidates"],
        dense=record["dense"],
        eligible=record["eligible"],
        events=keep,
        review=review,
    )
    for j, t in enumerate(("36", "54"), 1):
        earlier = record[t]
        base = earlier["previous"]
        delta = np.bincount(["NSVFQU".index(e[j]) for e in keep], minlength=6)
        delta[4] = 0
        cm = np.array(base["cm"])
        cm[:, 1] -= delta
        cm[:, 0] += delta
        if np.any(cm < 0):
            raise ValueError("Invalid event ledger")
        calls = np.asarray(base["calls"]) - [len(keep), 0]
        result[t] = dict(previous=base, unguarded=earlier["adaptive"], adaptive=dict(cm=cm, calls=calls))
    return result


def groups(rows):
    dev = rows["development"]
    mixed = {
        k: v
        for k, v in dev.items()
        if sum(v["36"]["previous"]["cm"][1]) and sum(v["36"]["previous"]["cm"][0])
    }
    return {
        k: summarize(v)
        for k, v in dict(
            **rows,
            mixed_development=mixed,
            without_p03991={k: v for k, v in dev.items() if k != "p03991"},
            pooled=rows["first"] | rows["replication"],
        ).items()
    }


def build():
    guard = read("regime-guard")
    if guard["sources"] != guard_sources() or np.any(
        np.asarray(guard["limits"]) < read("regime-frozen")["limits"]
    ):
        raise ValueError("Changed guard")
    first = read("regime-results")["records"]
    inputs = dict(
        development=first["development"],
        first=first["fresh"],
        replication=read("regime-repeat")["records"],
    )
    return {
        name: {k: guarded(r, guard["limits"]) for k, r in group.items()}
        for name, group in inputs.items()
    }


if __name__ == "__main__":
    rows = build()
    save(
        REPORT / "regime-guard-results.json", dict(sources=sources(), records=rows, groups=groups(rows))
    )
    for name, render in (("events", log), ("patients", table)):
        (REPORT / f"regime-guard-{name}.csv").write_text(render(rows), encoding="utf8", newline="")
