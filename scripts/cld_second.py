"""Confirm frozen margins on later segments from 24 other screened patients."""

import csv
import json
from pathlib import Path
from io import StringIO
import numpy as np
from scripts.cld_cache import prepare
from scripts.cld_report import audit, table, summary, HEADER, read, digest, split, REPORT, save
from scripts.cld_reserve_second import FILE, FIRST


def cohort():
    dev, _ = split()
    data = json.loads(FILE.read_text())
    first = json.loads(FIRST.read_text())
    records = data["records"]
    hashes = {r["hashes"]["dat"] for r in records.values()}
    if (
        len(records) != 24
        or set(records) & (set(dev) | set(first["records"]))
        or len(hashes) != len(records)
        or records.keys() != data["screen"].keys()
        or any(
            r["segment"].split("/")[1] != k or r["segment"] not in first["counts"]
            for k, r in records.items()
        )
    ):
        raise ValueError("Invalid replication sample")
    return {k: r for k, r in records.items() if not data["screen"][k]["sparse"]}


def run():
    keys = cohort()
    prepare(keys)
    cfg = read("cld-frozen")
    stream = StringIO()
    w = csv.writer(stream, lineterminator="\n")
    w.writerow(HEADER)
    rows = {k: audit(k, r, "second", cfg, w) for k, r in keys.items()}
    counts = json.loads(FIRST.read_text())["counts"]
    for k, r in rows.items():
        ref = counts[keys[k]["segment"]]
        for t in ("36", "54"):
            np.testing.assert_equal(r[t]["previous"]["cm"].sum(1)[:3], [ref[n] for n in "NSV"])
    for name, text in (("events", stream.getvalue()), ("patients", table({"second": rows}))):
        (REPORT / f"cld-second-{name}.csv").write_text(text, encoding="utf-8", newline="")
    files = [
        FILE,
        FIRST,
        Path("scripts/cld_second.py"),
        Path("scripts/cld_reserve_second.py"),
        REPORT / "cld-results.json",
        REPORT / "cld-second-events.csv",
        REPORT / "cld-second-patients.csv",
    ]
    save(
        REPORT / "cld-second.json",
        dict(
            sources={p.as_posix(): digest(p) for p in files},
            groups={"second": summary(rows)},
            cases={
                k: dict(changes=r["changes"], timing=r["timing"], at100=r["audit36"], at150=r["audit54"])
                for k, r in rows.items()
            },
        ),
    )
    print(summary(rows)["36"]["coverage"])


if __name__ == "__main__":
    run()
