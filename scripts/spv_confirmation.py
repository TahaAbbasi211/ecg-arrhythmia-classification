"""Confirm frozen SPV on a second patient-disjoint, short-interval enriched cohort."""

import csv
import json
from concurrent.futures import ProcessPoolExecutor
from io import StringIO
from pathlib import Path
import numpy as np
from scripts.spv_report import audit, summary, table, HEADER, prepare, initial
from scripts.spv_reserve import FILE, FIRST
from scripts.spv_replay import replay
from scripts.spv_train import sources, split, read, digest
from src.research import REPORT, save


def confirmation():
    dev, _ = split()
    reserved = json.loads(FILE.read_text())
    first = json.loads(FIRST.read_text())["records"]
    donor = set().union(*(b["patient"] for b in read("pic-frozen")["model"]["banks"]))
    records = reserved["records"]
    hashes = [r["hashes"]["dat"] for r in [*records.values(), *first.values()]]
    if (
        len(records) != 24
        or (set(dev) | donor | set(first)).intersection(records)
        or len(set(hashes)) != len(hashes)
        or records.keys() != reserved["screen"].keys()
    ):
        raise ValueError("Invalid replication cohort")
    return {k: r for k, r in records.items() if not reserved["screen"][k]["sparse"]}


def run():
    cfg = read("spv-frozen")
    if cfg["sources"] != sources():
        raise ValueError("Changed model")
    _, first = split()
    held = confirmation()
    prepare(held)
    stream = StringIO()
    w = csv.writer(stream, lineterminator="\n")
    w.writerow(HEADER)
    records = {k: audit(k, "confirmation", cfg, w) for k in held}
    counts = initial()["counts"]
    for k, row in records.items():
        for key in ("36", "54"):
            np.testing.assert_equal(row[key]["previous"]["cm"].sum(1)[:3], [counts[k][c] for c in "NSV"])
    print(len(records), sum(len(r["changes"]) for r in records.values()), flush=True)
    old = {k: audit(k, "held", cfg, csv.writer(StringIO())) for k in first}
    np.testing.assert_equal(summary(old), read("spv-results")["groups"]["held"])
    for name, text in (("events", stream.getvalue()), ("patients", table({"confirmation": records}))):
        (REPORT / f"spv-confirmation-{name}.csv").write_text(text, encoding="utf8", newline="")
    cases = {
        k: dict(changes=r["changes"], at100=r["audit36"], at150=r["audit54"]) for k, r in records.items()
    }
    keys = [
        k for k, r in cases.items() if len(r["changes"]) or r["at100"]["errors"] or r["at150"]["errors"]
    ]
    if not keys:
        keys.append(max(records, key=lambda k: records[k]["eligible"]))
    raw = {}
    with ProcessPoolExecutor(4) as pool:
        for k, r in zip(keys, pool.map(replay, [(k, held[k]) for k in keys]), strict=True):
            np.testing.assert_equal(r["changes"], cases[k]["changes"])
            raw[k] = r
            print(k, len(r["changes"]), flush=True)
    files = [
        FILE,
        *[Path(f"scripts/spv_{name}.py") for name in ("confirmation", "reserve", "report", "replay")],
        REPORT / "spv-results.json",
        REPORT / "spv-confirmation-events.csv",
        REPORT / "spv-confirmation-patients.csv",
    ]
    save(
        REPORT / "spv-confirmation.json",
        dict(
            sources={f.as_posix(): digest(f) for f in files},
            groups=dict(confirmation=summary(records), combined=summary(old | records)),
            cases=cases,
            replay=raw,
        ),
    )


if __name__ == "__main__":
    run()
