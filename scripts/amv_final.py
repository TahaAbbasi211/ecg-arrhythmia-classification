"""Audit the revised threshold and confirm it with 32 additional patients."""

from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
import csv
import json
from io import StringIO
from pathlib import Path
import numpy as np
from scripts.amv_confirmation import FILE, select
from scripts.amv_freeze import sources, split
from scripts.amv_report import evaluate, summary, table, initial, read
from scripts.verify_assets import digest
from src.research import REPORT, save


def audit(item):
    role, k, limits = item
    stream = StringIO()
    row = evaluate(k, limits, csv.writer(stream, lineterminator="\n"), role)
    return row, stream.getvalue()


def groups():
    extra = json.loads(FILE.read_text())
    first, second = split()
    if extra != select() or read("amv-frozen")["sources"] != sources():
        raise ValueError("Changed reservation or policy")
    cohort = dict(development=first, held=second, confirmation=extra["records"])
    keys = [k for group in cohort.values() for k in group]
    hashes = [r["hashes"]["dat"] for group in cohort.values() for r in group.values()]
    if len(set(keys)) != len(keys) or len(set(hashes)) != len(keys):
        raise ValueError("Non-independent confirmation")
    return cohort, {k: extra[k] for k in ("limits", "routes")}


if __name__ == "__main__":
    cohort, cfg = groups()
    previous = read("amv-results")["records"]
    counts = initial()["counts"]
    records = {}
    ledger = (REPORT / "amv-events.csv").read_text().splitlines(keepends=True)
    lines = [ledger[0]]
    cached = defaultdict(list)
    for line in ledger[1:]:
        cached[next(csv.reader([line]))[1]].append(line)
    with ProcessPoolExecutor(3) as pool:
        for role, patients in cohort.items():
            rows = {}
            # Only the decision margin changed. Reuse earlier patient rows
            # with no eligible beat, rematch every other patient from scratch.
            jobs = [
                (role, k, cfg) for k in patients if role not in previous or previous[role][k]["eligible"]
            ]
            results = dict(zip([k for _, k, _ in jobs], pool.map(audit, jobs), strict=True))
            for k in patients:
                if k in results:
                    row, events = results[k]
                else:
                    row = previous[role][k]
                    if len(cached[k]) != row["candidates"] or row["changes"]:
                        raise ValueError("Invalid cached decisions")
                    events = "".join(cached[k])
                if role in previous:
                    prior = previous[role][k]
                    if not set(row["changes"]).issubset(prior["changes"]):
                        raise ValueError("Unexpected additional change")
                    for t in ("36", "54"):
                        np.testing.assert_equal(row[t]["previous"], prior[t]["previous"])
                else:
                    for t in ("36", "54"):
                        np.testing.assert_equal(
                            row[t]["previous"]["cm"].sum(1)[:3], [counts[k][c] for c in "NSV"]
                        )
                rows[k] = row
                lines.append(events)
                if len(rows) % 50 == 0:
                    print(role, len(rows), flush=True)
            print(role, len(rows), flush=True)
            records[role] = rows
    files = [
        FILE,
        Path("scripts/amv_confirmation.py"),
        Path("scripts/amv_final.py"),
        REPORT / "amv-results.json",
        REPORT / "amv-events.csv",
        Path("scripts/amv_report.py"),
    ]
    save(
        REPORT / "amv-final.json",
        dict(
            sources={f.as_posix(): digest(f) for f in files},
            records=records,
            groups={n: summary(g) for n, g in records.items()},
        ),
    )
    (REPORT / "amv-final-patients.csv").write_text(table(records), encoding="utf8", newline="")
    (REPORT / "amv-final-events.csv").write_text("".join(lines), encoding="utf8", newline="")
