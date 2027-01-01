"""Audit new patients and retain the independent comparisons separately."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
from scripts.pic_report import setup, audit, HEADER, summary, table, initial, read
from scripts.pic_reserve import select, FILE
from scripts.pic_train import sources, split
from scripts.verify_assets import digest
from src.research import REPORT, save


def cohort():
    cfg = read("pic-frozen")
    data = json.loads(FILE.read_text())
    if data != select() or sources() != cfg["sources"]:
        raise ValueError("Changed reservation or scores")
    old, first = split(cfg["model"])
    new = data["records"]
    ids = [*old, *first, *new]
    hashes = [r["hashes"]["dat"] for r in [*old.values(), *first.values(), *new.values()]]
    if len(set(ids)) != len(ids) or len(set(hashes)) != len(ids):
        raise ValueError("Repeated patient or signal")
    return new


if __name__ == "__main__":
    group = cohort()
    rows = {}
    lines = [",".join(HEADER) + "\n"]
    counts = initial()["counts"]
    with ProcessPoolExecutor(4, initializer=setup) as pool:
        for k, (row, stream) in zip(group, pool.map(audit, [("held", k) for k in group]), strict=True):
            for tol in ("36", "54"):
                np.testing.assert_equal(
                    row[tol]["previous"]["cm"].sum(1)[:3], [counts[k][c] for c in "NSV"]
                )
            rows[k] = row
            lines.append(stream.replace("held,", "replication,"))
    first = read("pic-results")["records"]["held"]
    files = [
        FILE,
        Path("scripts/pic_reserve.py"),
        Path("scripts/pic_replication.py"),
        Path("scripts/pic_report.py"),
        REPORT / "pic-results.json",
    ]
    save(
        REPORT / "pic-replication.json",
        dict(
            sources={f.as_posix(): digest(f) for f in files},
            records=rows,
            summary=summary(rows),
            combined=summary(first | rows),
        ),
    )
    (REPORT / "pic-replication-events.csv").write_text("".join(lines), encoding="utf8", newline="")
    (REPORT / "pic-replication-patients.csv").write_text(
        table({"replication": rows}), encoding="utf8", newline=""
    )
