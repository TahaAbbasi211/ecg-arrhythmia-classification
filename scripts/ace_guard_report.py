"""Re-evaluate the recurrence guard, keeping the unsuccessful first screen separate."""

import argparse
import json
from pathlib import Path
import numpy as np
from scripts.ace_audit import corrections
from scripts.ace_report import cache, download, events, history, read, summarize, table, FIELDS
from scripts.ace_repeat import FILE, selection, rank
from scripts.lpr_audit import labels
from scripts.rsn_metrics import reference, measure
from scripts.verify_assets import digest
from src.ace_guard import policy
from src.research import REPORT, RUN, save

DEV = RUN / "ace-guard-replay.json"


def sources():
    paths = [
        Path("scripts/ace_guard_report.py"),
        Path("src/ace_guard.py"),
        Path("scripts/ace_repeat.py"),
        Path("scripts/ace_audit.py"),
        Path("scripts/ace_report.py"),
        REPORT / "ace-frozen.json",
        REPORT / "ace-results.json",
        REPORT / "ace-audit.json",
    ]
    return {p.as_posix(): digest(p) for p in paths}


def evaluate(k, hashes, frozen, old=None):
    download((k, hashes))
    with np.load(cache(k)) as f:
        dense = bool(f["dense"])
        grids, d = policy(dict(f), frozen)
    p, base = grids["previous"]
    active = np.flatnonzero(base == 1)
    t, y = reference(k)
    result = dict(
        candidates=len(active),
        dense=dense,
        eligible=int(d["eligible"].sum()),
        expanded=int(d["expanded"].sum()),
        newly_eligible=int((d["expanded"] & ~d["eligible"]).sum()),
        supported=d["supported"],
        events=[],
    )
    truth = []
    for tol in (36, 54):
        key = str(tol)
        truth.append(labels(p, t, y, tol))
        row = {}
        for name, (q, pred) in grids.items():
            np.testing.assert_equal(p, q)
            if ((base != pred) & ~((base == 1) & (pred == 0))).any():
                raise ValueError("Unexpected change")
            current = measure(q, t, y, tol, pred)
            row[name] = dict(cm=current["cm"], calls=np.bincount(pred, minlength=7)[1:3])
        if old is not None:
            for current, original in (("previous", "previous"), ("unguarded", "adaptive")):
                np.testing.assert_equal(row[current]["cm"], old[key][original]["cm"])
        result[key] = row
    for i in np.flatnonzero(d["correct"]):
        j = active[i]
        result["events"].append(
            [
                int(p[j]),
                str(d["route"][i]),
                *["NSVFQU"[r[j]] for r in truth],
                *[float(d[f][i]) for f in FIELDS],
            ]
        )
    return result


def replay():
    frozen = read("ace-frozen")
    first = read("ace-results")["records"]
    keys = history()
    from scripts.ace_data import selection as original

    keys.update(original()["records"])
    rows = {}
    for name, data in first.items():
        group = {}
        for k, r in data.items():
            if r["expanded"]:
                group[k] = evaluate(k, keys[k], frozen, r)
            else:
                # The guard only vetoes actions, so an empty candidate set is invariant.
                unchanged = dict(r)
                for t in ("36", "54"):
                    assert r[t]["adaptive"] == r[t]["previous"]
                    unchanged[t] = dict(r[t], unguarded=r[t]["adaptive"])
                group[k] = unchanged
        rows[name] = group
    save(DEV, dict(sources=sources(), records=rows))


def groups(rows, arms):
    result = dict(rows)
    result["mixed"] = {k: r for k, r in rows["fresh"].items() if arms[k] != "negative"}
    result["negative"] = {k: r for k, r in rows["fresh"].items() if arms[k] == "negative"}
    return {k: summarize(group) for k, group in result.items() if group}


def replicate():
    saved = json.loads(DEV.read_text())
    if saved["sources"] != sources():
        raise ValueError("Rebuild guard comparison")
    first = saved["records"]
    data = selection()
    from scripts.ace_repeat import history as prior

    earlier = prior()
    records = data["records"]
    seen = {r["dat"] for r in earlier.values()}
    if set(records) & set(earlier) or len({v["dat"] for v in records.values()} - seen) != len(records):
        raise ValueError("Repeated patient or waveform")
    if (
        rank(data["counts"]) != data["arms"]
        or set(records) != set(data["yield"])
        or set(records) != set(data["arms"])
    ):
        raise ValueError("Incomplete second screen")
    frozen = read("ace-frozen")
    fresh = {k: evaluate(k, records[k], frozen) for k, r in data["yield"].items() if r["sparse"]}
    rows = dict(development=first["development"], replay=first["held"], fresh=fresh)
    save(
        REPORT / "ace-guard.json",
        dict(
            sources=sources() | {FILE.as_posix(): digest(FILE)},
            groups=groups(rows, data["arms"]),
            records=rows,
        ),
    )
    for name, render in (("corrections", corrections), ("events", events), ("patients", table)):
        (REPORT / f"ace-guard-{name}.csv").write_text(render(rows), encoding="utf8", newline="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    replay() if parser.parse_args().replay else replicate()
