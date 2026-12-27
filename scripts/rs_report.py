"""Check patient separation and replay N-only queues without ECGs or neural inference."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from scripts.dro_report import read
from scripts.mt_report import assess
from scripts.rs_fetch import FILE_NEW, used
from scripts.verify_assets import digest
from scripts.vft_metrics import summary
from src.research import REPORT, save
from src.residual_policy import COLUMNS, queues, fallback

COHORTS = ("svdb", "mitdb", "ltdb", "ltafdb", "nsrdb", "nsrdb_trim")


def frozen():
    cfg = read("rs-frozen")
    for field, path in (
        ("parent", REPORT / "mt-frozen.json"),
        ("prior", REPORT / "mt-summary.json"),
        ("controls", FILE_NEW),
    ):
        if cfg[field] != digest(path):
            raise ValueError("Parent or cohort changed")
    if cfg["patients"] != read("tcp-frozen")["folds"] or set(cfg["patients"].values()) != set(range(4)):
        raise ValueError("Changed development patients")
    for name in COLUMNS[1:]:
        if cfg["models"][name] != sha256((REPORT / f"rs-{name}.npz").read_bytes()).hexdigest():
            raise ValueError("Changed student")
    return cfg


def replay(record, cfg):
    rows = record["rows"]
    ids, base, y = [np.array([r[i] for r in rows], int) for i in range(3)]
    if (
        not np.isin(y, range(6)).all()
        or (base != 0).any()
        or (np.diff(ids) <= 0).any()
        or (ids < 0).any()
        or (ids >= record["events"]).any()
    ):
        raise ValueError("Invalid N proposal")
    s = np.array([r[3] for r in rows], np.float32).reshape(-1, len(COLUMNS))
    chosen = queues(base, s, cfg)
    if {k: ids[q].tolist() for k, q in chosen.items()} != record["queues"]:
        raise ValueError("Mismatched queue")
    if len(chosen["fixed5"]) != min(record["normal"], 5):
        raise ValueError("Truncated queue")
    chosen["fallback"] = fallback(chosen, s)[0]
    return {k: [(0, int(y[i])) for i in q] for k, q in chosen.items()}


def audit(db, records, cfg):
    if any(db + "-" + k in cfg["patients"] or (db == "mitdb" and k == "202") for k in records):
        raise ValueError("Development overlap")
    if db == "ltafdb":
        if set(records) & used() or records.keys() != json.loads(FILE_NEW.read_text()).keys():
            raise ValueError("Changed controls")
    elif db in ("nsrdb", "nsrdb_trim"):
        inventory = json.loads(Path("configs/residual-nsrdb.json").read_text())
        positive = {k: v["F"] for k, v in inventory.items() if v["F"]}
        if len(inventory) != 18 or positive != {k: sum(r["cm"][3]) for k, r in records.items()}:
            raise ValueError("Incomplete NSRDB F inventory")
    else:
        previous = read("mt-" + db)["records"]
        if previous.keys() != records.keys() or any(
            r["cm"] != previous[k]["cm"] or r["events"] != previous[k]["events"]
            for k, r in records.items()
        ):
            raise ValueError("Changed patient comparator")


def report(db, cfg):
    log = read("rs-" + db)
    if log["frozen"] != digest(REPORT / "rs-frozen.json"):
        raise ValueError("Stale scores")
    records = log["records"]
    audit(db, records, cfg)
    before = np.array([r["cm"] for r in records.values()], int)
    if before.shape != (len(records), 6, 7) or (before < 0).any():
        raise ValueError("Invalid comparator")
    patients = [replay(r, cfg) for r in records.values()]
    auto = {k: assess(before, [p[k] for p in patients], False) for k in ("automatic", "confidence_only")}
    review = {}
    for name in patients[0]:
        if name in auto:
            continue
        selected = [p[name] for p in patients]
        counts = [len(q) for q in selected]
        stats = assess(before, selected, True)
        stats.update(
            budgets=np.bincount(counts, minlength=6).tolist(),
            saved_vs_three=int(sum(len(p["ensemble_fixed"]) for p in patients) - sum(counts)),
        )
        review[name] = stats
    return dict(
        patients=len(records),
        events=sum(r["events"] for r in records.values()),
        normal=sum(r["normal"] for r in records.values()),
        hidden=int(before[:, 3, 0].sum()),
        positive=int((before[:, 3, 0] > 0).sum()),
        before=summary(before.sum(0)),
        automatic=auto,
        perfect_confirmation=review,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    cfg = frozen()
    result = {db: report(db, cfg) for db in COHORTS}
    if args.write:
        save(REPORT / "rs-summary.json", result)
    if result != read("rs-summary"):
        raise ValueError("Summary drift")
    for db, r in result.items():
        print(
            db,
            r["hidden"],
            r["positive"],
            "confidence FP",
            r["automatic"]["confidence_only"]["added_fp"],
        )
        for name in ("teacher_fixed", "ensemble_fixed", "ensemble", "combined", "fallback"):
            a = r["perfect_confirmation"][name]
            print(name, a["selected"], a["correct"], a["patients"], a["outside_largest"])
