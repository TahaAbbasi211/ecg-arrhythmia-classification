"""Audit patient splits and replay automatic controls and simulated perfect F confirmation."""

import argparse
from hashlib import sha256
import numpy as np
from scripts.dro_report import read
from scripts.verify_assets import digest
from scripts.vft_metrics import summary
from src.metrics import ratio
from src.mt_policy import MODES, NAMES, BUDGET, backlog, choose
from src.research import CFG, REPORT, save


def frozen():
    cfg = read("mt-frozen")
    if cfg["budget"] != BUDGET or cfg["parent"] != digest(REPORT / "mr-summary.json"):
        raise ValueError("Changed comparator or budget")
    patients = read("tcp-frozen")["folds"]
    for mode in MODES:
        model = cfg["models"][mode]
        if model["sha256"] != sha256((REPORT / f"mt-{mode}.npz").read_bytes()).hexdigest():
            raise ValueError("Model hash mismatch")
        drop = {"mitdb-208"} if mode == "exclude208" else set()
        for row, part in zip(model["folds"], [0, 1, 2, 3, None], strict=True):
            held = {k for k, v in patients.items() if v == part}
            if (
                row["fold"] != part
                or set(row["test"]) != held
                or set(row["train"]) != set(patients) - held - drop
            ):
                raise ValueError("Changed patient split")
    return cfg, patients


def replay(record, cfg):
    rows = record["rows"]
    ids, p, y = [np.array([r[i] for r in rows], int) for i in range(3)]
    if (
        not np.isin(y, range(6)).all()
        or (np.diff(ids) <= 0).any()
        or (ids < 0).any()
        or (ids >= record["events"]).any()
    ):
        raise ValueError("Invalid detection log")
    s = np.array([r[3] for r in rows], np.float32).reshape(-1, len(MODES))
    z = np.zeros((len(ids), 10), np.float32)
    z[:, 3:5] = np.array([r[4] for r in rows]).reshape(-1, 2)
    queues = choose(p, s, z, cfg)
    if {k: ids[v].tolist() for k, v in queues.items()} != record["queues"]:
        raise ValueError("Queue replay mismatch")
    queues["backlog"] = backlog(queues)
    queues["backlog_single"] = backlog(queues, "single")
    return {k: list(zip(p[v].tolist(), y[v].tolist(), strict=True)) for k, v in queues.items()}


def assess(before, selected, manual):
    after = before.copy()
    count = 0
    source = np.zeros(7, int)
    unknown = 0
    for j, queue in enumerate(selected):
        count += len(queue)
        for p, y in queue:
            if y == 4:
                unknown += 1
                continue
            if manual and y != 3:
                continue
            if y == 3:
                source[p] += 1
            after[j, y, p] -= 1
            after[j, y, 3] += 1
    if (after < 0).any():
        raise ValueError("Invalid transitions")
    np.testing.assert_array_equal(before.sum(2), after.sum(2))
    hits = after[:, 3, 3] - before[:, 3, 3]
    draws = np.random.default_rng(CFG["seed"]).choice(hits, (CFG["bootstrap"], len(hits)))
    a, b = summary(before.sum(0)), summary(after.sum(0))

    def maintained(label, metric):
        v, w = a[label][metric], b[label][metric]
        return v is None or (w is not None and w >= v)

    return dict(
        after=b,
        selected=count,
        unknown=unknown,
        correct=int(hits.sum()),
        from_class=source.tolist(),
        yield_per_request=ratio(hits.sum(), count),
        patients=int((hits > 0).sum()),
        outside_largest=int(hits.sum() - hits.max()),
        interval=np.percentile(draws.sum(1), [2.5, 97.5]).tolist(),
        added_fp=int(b["F"]["predicted"] - a["F"]["predicted"] - hits.sum()),
        protected=all(maintained(k, m) for k in "NSV" for m in ("precision", "recall", "f1")),
        precision_preserved=maintained("F", "precision"),
    )


def report(db, cfg, patients):
    log = read("mt-" + db)
    records = log["records"]
    if (
        log["frozen"] != digest(REPORT / "mt-frozen.json")
        or records.keys() != read("mr-" + db)["groups"]["full"].keys()
    ):
        raise ValueError("Changed protocol or cohort")
    if any(db + "-" + k in patients or (db == "mitdb" and k == "202") for k in records):
        raise ValueError("Development patient in evaluation")
    before = np.array([r["cm"] for r in records.values()], int)
    a = summary(before.sum(0))
    if a != read("mr-summary")[db]["full"]["methods"]["sparse"]["after"]:
        raise ValueError("Parent metrics drift")
    queues = [replay(r, cfg) for r in records.values()]
    auto = {k: assess(before, [q[k] for q in queues], False) for k in ("automatic", "confidence_only")}
    review = {
        k: {str(n): assess(before, [q[k][:n] for q in queues], True) for n in (1, 3, 5)}
        for k in queues[0]
        if k not in auto
    }
    ap = [r["ap"] for r in records.values() if r["ap"]]
    return dict(
        before=a,
        patients=len(records),
        events=sum(r["events"] for r in records.values()),
        positive_patients=int((before[:, 3].sum(1) > 0).sum()),
        eligible_positive_patients=len(ap),
        macro_ap={k: float(np.mean([r[k] for r in ap])) for k in NAMES},
        automatic=auto,
        perfect_confirmation=review,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    cfg, patients = frozen()
    result = {db: report(db, cfg, patients) for db in ("svdb", "mitdb", "ltdb")}
    if args.write:
        save(REPORT / "mt-summary.json", result)
    if read("mt-summary") != result:
        raise ValueError("Summary drift")
    for db, r in result.items():
        print(db, r["automatic"]["automatic"]["correct"], r["automatic"]["confidence_only"]["added_fp"])
        for name in ("mixed", "backlog", "chronological", "full", "single", "exclude208"):
            row = r["perfect_confirmation"][name]["5"]
            print(
                name,
                row["correct"],
                row["patients"],
                row["outside_largest"],
                row["from_class"],
                row["interval"],
            )
