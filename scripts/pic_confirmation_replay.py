"""Replay each replication opportunity and any changed call from the native lead."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import csv
import json
import numpy as np
from scripts.pic_reserve import FILE
from scripts.pic_replay import replay, read
from scripts.verify_assets import digest
from src.research import REPORT, save


def cases_for_replay(records):
    cases = {k for k, r in records.items() if r["changes"] or r["audit36"]["missed"]}
    # Include the closest abstention per represented group even without V errors.
    best = {}
    with (REPORT / "pic-replication-events.csv").open(newline="") as stream:
        for event in csv.DictReader(stream):
            if int(event["eligible"]) and not int(event["changed"]):
                group = event["group"]
                best[group] = max(
                    best.get(group, (-np.inf, "")), (float(event["margin"]), event["patient"])
                )
    cases.update(k for _, k in best.values())
    return sorted(cases)


if __name__ == "__main__":
    records = read("pic-replication")["records"]
    native = json.loads(FILE.read_text())["records"]
    cases = cases_for_replay(records)
    with ProcessPoolExecutor(4) as pool:
        rows = {}
        for k, r in zip(cases, pool.map(replay, [(k, native[k]) for k in cases]), strict=True):
            np.testing.assert_equal(r["changes"], records[k]["changes"])
            rows[k] = r
            print(k, len(r["changes"]), flush=True)
    files = [
        FILE,
        REPORT / "pic-replication-events.csv",
        Path("scripts/pic_confirmation_replay.py"),
        Path("scripts/pic_replay.py"),
        REPORT / "pic-replication.json",
    ]
    save(
        REPORT / "pic-confirmation-replay.json",
        dict(records=rows, sources={f.as_posix(): digest(f) for f in files}),
    )
