"""Offline reviewer routing. Keep the audit output separate from blinded read requests."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scripts.cb_review import load_batch, table
from scripts.cr_report import Cache, frozen
from scripts.dro_report import read
from scripts.rc_report import settings, predictor
from scripts.verify_assets import digest
from src.research import REPORT
from src.group_safety import assess
from src.reviewer_consensus import reliability, route
from src.reviewer_drift import guarded_queue
from src.reviewer_weighting import POOLED, weighted_queue

LABELS = "NSVFQX"
MONITORED = ("guarded", "balanced", "screened", "lock_v")
WEIGHTED = ("robust", *POOLED, "group_safe")
SAFETY_FIELDS = ["v_score", "v_cutoff", "v_retained"]
WEIGHTED_FIELDS = ["target_share", "drift_score", "needs_confirmation"]
COLUMNS = [
    "patient",
    "peak_360hz",
    "previous",
    "reader",
    "first",
    "other",
    "second",
    "prior",
    "posterior",
    "request_reader",
    "request_read",
    "decision",
]


def safeguards(graphs, cases):
    report = read("gs-summary")
    if (
        digest(REPORT / "gs-frozen.json") != report["frozen"]
        or digest(Path("src/group_safety.py")) != report["rule"]
    ):
        raise ValueError("Changed V safeguard")
    model = read("gs-frozen")["model"]
    fields = [["", "", ""] for _ in cases]
    for key, g in graphs.items():
        ids = [j for j, c in enumerate(cases) if c.key == key]
        if not ids:
            continue
        batch = [cases[j] for j in ids]
        check = assess(
            g,
            [c.node for c in batch],
            [c.first for c in batch],
            [-1 if c.second is None else c.second for c in batch],
            [c.accepted for c in batch],
            model,
        )
        for i, j in enumerate(ids):
            c = cases[j]
            if g["base"][c.node] == 2 and c.accepted and c.second is None:
                fields[j] = [check["score"][i], check["cutoff"][i], int(check["hold"][i])]
                if check["hold"][i]:
                    c.accepted = False
    return fields


def review(timelines, budget, readers, answers, mode, tie_seed=0):
    cfg = settings()
    parent, cb, _, _ = frozen()
    graphs = {}
    for key, (peaks, base, g, _) in timelines.items():
        if (
            len(peaks) != len(base)
            or (np.diff(peaks) <= 0).any()
            or not np.array_equal(base[g["ids"]], g["base"])
        ):
            raise ValueError("Ambiguous timeline")
        graphs[key] = g
    cache = Cache(graphs, cb, parent)
    cases = []
    monitors = {}
    streams = {k: cache.stream(k, "redundant") for k in graphs}
    predict = predictor(cache, cfg["model"])
    if mode in WEIGHTED:
        from scripts.rw_report import frozen as weighting_settings

        if digest(REPORT / "rw-frozen.json") != read("rw-summary")["frozen"]:
            raise ValueError("Changed reviewer calibration")
        limits = weighting_settings()[1]
        allocation = "symmetric" if mode == "group_safe" else mode
        queue = weighted_queue(
            streams, graphs, predict, budget, readers, cases, limits, allocation, tie_seed
        )
    elif mode in MONITORED:
        from scripts.rd_freeze import protocol

        if protocol() != read("rd-frozen"):
            raise ValueError("Changed reviewer protocol")
        queue = guarded_queue(streams, graphs, predict, budget, readers, cases, monitors, mode)
    else:
        queue = route(streams, graphs, predict, budget, readers, cfg["rule"], cases, mode)

    def peak(c):
        return int(timelines[c.key][0][graphs[c.key]["ids"][c.node]])

    pending = next(queue, None)
    for k, i, n, r, label in answers:
        if pending is None:
            raise ValueError("Unexpected replies after stop")
        case, reader, stage = pending
        if (k, i, n, r) != (case.key, peak(case), stage, reader) or label not in set(LABELS):
            raise ValueError(
                "Expected the requested patient, peak, read number, reader and NSVFQX label"
            )
        try:
            pending = queue.send(LABELS.index(label))
        except StopIteration:
            pending = None

    safety = mode == "group_safe"
    fields = safeguards(graphs, cases) if safety and pending is None else None
    rows = []
    for step, c in enumerate(cases, 1):
        base = graphs[c.key]["base"][c.node]
        original = "REVIEW" if base == 6 else "NSVFX"[base]
        request = pending[1:] if pending and pending[0] is c else ("", 0)
        # A deferred second read may still reverse a previous provisional F.
        decision = "PENDING" if pending else ("F" if c.accepted else original)
        rows.append(
            [
                c.key,
                peak(c),
                original,
                c.reader,
                "" if c.first is None else LABELS[c.first],
                c.other or "",
                "" if c.second is None else LABELS[c.second],
                c.prior,
                "" if c.score is None else c.score,
                *request,
                decision,
                *([int(monitors[c.reader].alarm_at == step)] if mode in MONITORED else []),
                *([c.share, c.suspicion, int(c.needs_confirmation)] if mode in WEIGHTED else []),
                *((fields[step - 1] if fields is not None else ["", "", ""]) if safety else []),
            ]
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument(
        "--mode",
        choices=("adaptive", "deferred", "single", *MONITORED, *WEIGHTED),
        default="adaptive",
        help="Monitored and weighted modes can accept a split vote outside V. Lock_v preserves every V.",
    )
    parser.add_argument("--answers", type=Path)
    parser.add_argument(
        "--tie-seed",
        type=int,
        default=0,
        help="Reproducible tie breaks in symmetric and group_safe. Keep fixed within a batch.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    readers = reliability(
        (r, g, int(tp), int(fn), int(fp), int(tn))
        for r, g, tp, fn, fp, tn in table(args.audit, ["reader", "stratum", "tp", "fn", "fp", "tn"])
    )
    answers = []
    if args.answers:
        answers = [
            (k, int(i), int(n), r, y)
            for k, i, n, r, y in table(
                args.answers, ["patient", "peak_360hz", "read", "reader", "label"]
            )
        ]
    rows = review(load_batch(args.batch), args.budget, readers, answers, args.mode, args.tie_seed)
    with args.output.open("x", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        if args.mode in MONITORED or args.mode in WEIGHTED:
            extra = WEIGHTED_FIELDS if args.mode in WEIGHTED else ["drift_alarm"]
            if args.mode == "group_safe":
                extra = extra + SAFETY_FIELDS
            writer.writerow(["lower_posterior" if k == "posterior" else k for k in COLUMNS] + extra)
        else:
            writer.writerow(COLUMNS)
        writer.writerows(rows)
    print(
        "Next request",
        next(((r[0], r[1], r[10], r[9]) for r in rows if r[10]), "none"),
        "Research only.",
    )


if __name__ == "__main__":
    from threadpoolctl import threadpool_limits
    import torch

    torch.set_num_threads(1)
    with threadpool_limits(1):
        main()
