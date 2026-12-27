"""Replay change-aware acquisition one verified answer at a time without neural inference."""

import argparse
import json
import numpy as np
from scripts.dc_fetch import SOURCE, DB
from scripts.dro_report import read
from scripts.mt_report import assess
from scripts.rs_report import frozen as previous
from scripts.verify_assets import digest
from scripts.vft_metrics import summary
from src.change_review import MODES, FOLLOW, sequence
from src.research import REPORT, save

COHORTS = ("svdb", "mitdb", "ltdb", "nsrdb_trim", "ltafdb", DB)


def frozen():
    cfg = read("dc-frozen")
    previous()
    if cfg["parent"] != digest(REPORT / "rs-frozen.json") or cfg["slpdb"] != digest(SOURCE):
        raise ValueError("Changed inputs")
    return cfg


def replay(record, extra, rule, mode):
    d = {k: np.asarray(v) for k, v in record["pool"].items()}
    ids = d["ids"].astype(int)
    n = len(ids)
    if (
        (np.diff(ids) <= 0).any()
        or (ids < 0).any()
        or (ids >= record["events"]).any()
        or not np.isin(d["base"], [0, 2, 4, 6]).all()
    ):
        raise ValueError("Invalid candidate")
    if d["similarity"].shape != (n, n) or not all(np.isfinite(v).all() for v in d.values()):
        raise ValueError("Invalid context")
    base = dict(zip(ids, d["base"].tolist(), strict=True))
    answers = dict(zip(ids, record["answers"], strict=True))
    near = extra["near"]
    if set(near) != {str(i) for i in ids} or set(extra["answers"]) != {
        str(i) for row in near.values() for i in row
    }:
        raise ValueError("Neighbour mismatch")
    for key, label in extra["answers"].items():
        i = int(key)
        if i < 0 or i >= record["events"] or base.get(i, 0) != 0 or answers.get(i, label) != label:
            raise ValueError("Invalid N neighbour")
        base[i] = 0
        answers[i] = label
    if not set(answers.values()) <= set(range(6)):
        raise ValueError("Invalid answer")
    # Only the response to the current query enters the policy.
    stream = sequence(d, rule, mode, near)
    trace = []
    asked = set()
    try:
        i = next(stream)
        while True:
            if i in asked:
                raise ValueError("Repeated request")
            asked.add(i)
            trace.append((i, base[i], answers[i]))
            i = stream.send(answers[i])
    except StopIteration:
        return trace


def report(db, cfg, near):
    log = read("dc-" + db)
    if log["frozen"] != digest(REPORT / "dc-frozen.json") or near["parent"] != digest(
        REPORT / f"dc-{db}.json"
    ):
        raise ValueError("Changed decision log")
    records = log["records"]
    if records.keys() != near["records"].keys():
        raise ValueError("Missing neighbour logs")
    if db == DB:
        inv = json.loads(SOURCE.read_text())
        if {k: r["F"] for k, r in inv.items() if r["F"]} != {
            k: sum(r["cm"][3]) for k, r in records.items()
        }:
            raise ValueError("SLPDB F references changed")
    else:
        ref = read("rs-" + db)["records"]
        if ref.keys() != records.keys() or any(
            (r["cm"], r["events"]) != (ref[k]["cm"], ref[k]["events"]) for k, r in records.items()
        ):
            raise ValueError("Changed comparator")
    patients = read("rs-frozen")["patients"]
    if any(db + "-" + k in patients or (db == "mitdb" and k == "202") for k in records):
        raise ValueError("Training overlap")
    before = np.array([r["cm"] for r in records.values()], int)
    methods = {}
    for mode in (*MODES, *FOLLOW):
        paths = {k: replay(r, near["records"][k], cfg["rule"], mode) for k, r in records.items()}
        selected = [[(p, y) for i, p, y in path] for path in paths.values()]
        a = assess(before, selected, True)
        a["hits"] = {
            k: [i for i, p, y in path if y == 3]
            for k, path in paths.items()
            if any(y == 3 for i, p, y in path)
        }
        a["budgets"] = np.bincount([len(q) for q in selected], minlength=9).tolist()
        a["by_request"] = [sum(len(q) > j and q[j][1] == 3 for q in selected) for j in range(8)]
        low = unscored = 0
        for key, hits in a["hits"].items():
            pool = records[key]["pool"]
            teacher = dict(zip(pool["ids"], pool["teacher"], strict=True))
            low += sum(i in teacher and teacher[i] < 0.5 for i in hits)
            unscored += sum(i not in teacher for i in hits)
        a["low_teacher_hits"] = low
        a["hits_without_logged_teacher"] = unscored
        methods[mode] = a
    return dict(
        patients=len(records),
        events=sum(r["events"] for r in records.values()),
        positive=int((before[:, 3].sum(1) > 0).sum()),
        automatic=summary(before.sum(0)),
        perfect_confirmation=methods,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    cfg = frozen()
    near = read("dc-neighbours")
    output = {db: report(db, cfg, near[db]) for db in COHORTS}
    if args.write:
        save(REPORT / "dc-summary.json", output)
    if output != read("dc-summary"):
        raise ValueError("Report drift")
    for db, r in output.items():
        print(db, r["events"], r["automatic"]["F"])
        for name in ("active", "sensitive", "extended"):
            a = r["perfect_confirmation"][name]
            print(
                name, a["correct"], a["selected"], a["patients"], a["low_teacher_hits"], a["after"]["F"]
            )
