"""Reconcile the strict comparison arm with the independent replication and stress trials."""

from pathlib import Path
import numpy as np
from scripts.cpt_inputs import dataset
from scripts.cpt_report import summarize, log, table
from scripts.cpt_stress import stress
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.research import REPORT, save


def sources():
    files = [Path("scripts/cpt_strict.py")]
    files.extend(REPORT / f"cpt-{k}.json" for k in ("results", "replication", "frozen", "stress"))
    return {f.as_posix(): digest(f) for f in files}


def strict_record(r):
    def adjust(event):
        if event[-1] == "":
            return event
        return [*event[:-1], event[-1] + 0.025]

    events = [adjust(e) for e in r["events"] if e[-2] > e[-1] + 0.025]
    row = dict(r, events=events, opportunities=[adjust(e) for e in r["opportunities"]])
    for j, t in enumerate(("36", "54"), 2):
        before, strict = r[t]["previous"], r[t]["strict"]
        cm = np.array(before["cm"])
        delta = np.bincount(["NSVFQU".index(e[j]) for e in events], minlength=6)
        delta[4] = 0
        cm[:, 1] -= delta
        cm[:, 2] += delta
        np.testing.assert_equal(cm, strict["cm"])
        np.testing.assert_equal(np.array(before["calls"]) + [-len(events), len(events)], strict["calls"])
        row[t] = dict(previous=before, adaptive=strict)
    return row


def groups():
    records = read("cpt-results")["records"]
    rows = {role: {k: strict_record(r) for k, r in group.items()} for role, group in records.items()}
    rows["replication"] = read("cpt-replication")["records"]
    keys = [k for g in rows.values() for k in g]
    if len(set(keys)) != len(keys):
        raise ValueError("Repeated native patient")
    return rows


if __name__ == "__main__":
    cfg = read("cpt-frozen")
    cfg["limits"] = np.array(cfg["limits"]) + 0.025
    rows = groups()
    save(
        REPORT / "cpt-strict.json",
        dict(
            sources=sources(),
            limits=cfg["limits"],
            groups={k: summarize(v) for k, v in rows.items()},
            trials=stress(dataset(), cfg),
        ),
    )
    for name, render in (("patients", table), ("events", log)):
        (REPORT / f"cpt-strict-{name}.csv").write_text(render(rows), encoding="utf8", newline="")
