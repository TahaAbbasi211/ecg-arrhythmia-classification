"""Audit context-based prioritization without changing the historical queue or any call."""

import csv
import json
from pathlib import Path
import numpy as np

from scripts.s_context_calibrate import FROZEN, GRID, inputs, sources
from scripts.s_review_report import RESULT, flagged, summarize
from scripts.s_review_train import cohort, dataset
from scripts.verify_assets import digest
from src.research import REPORT, save
from src.s_review_context import defer

OUTPUT = REPORT / "s-context-results.json"
LEDGER = REPORT / "s-context-queue.csv"


def config():
    cfg = json.loads(FROZEN.read_text())
    if cfg["sources"] != sources() or cfg["grid"] != GRID:
        raise ValueError("Stale context rule")
    return cfg


def prior_by_score(scores, queue, budget):
    ids = np.flatnonzero(queue)
    selected = np.zeros_like(queue)
    selected[ids[np.argsort(scores[ids], kind="stable")[:budget]]] = True
    return selected


def audit(keys, counts, data, model, limit, cfg, calibration=False):
    x, refs, owner, peaks = data
    scores, _, queue = flagged(x, model, limit)
    later = defer(x, queue, GRID[cfg["chosen"]])
    first = queue & ~later
    masks = dict(
        original=queue,
        first=first,
        later=later,
        score_only=prior_by_score(scores, queue, int(first.sum())),
    )
    if calibration:
        if set(cfg["omitted"]) != set(keys):
            raise ValueError("Wrong omission groups")
        cross = np.zeros_like(queue)
        for k, i in cfg["omitted"].items():
            mask = owner == k
            cross[mask] = defer(x[mask], queue[mask], GRID[i])
        if cross.sum() != cfg["leave_one_out_deferred"] or later.sum() != cfg["deferred"]:
            raise ValueError("Calibration changed")
        masks["omitted_first"] = queue & ~cross
        masks["omitted_score_only"] = prior_by_score(scores, queue, int(masks["omitted_first"].sum()))
    result = dict(patients=len(keys))
    for j, ms in enumerate(("100", "150")):
        support = sum(counts[k, ms][0] for k in keys)
        result[ms] = {name: summarize(refs[:, j], owner, mask, support) for name, mask in masks.items()}
    ordered = np.argsort(scores, kind="stable")
    ledger = [(owner[i], peaks[i], scores[i], *refs[i]) for i in ordered if later[i]]
    return result, ledger


def run():
    model, limit = inputs()
    cfg = config()
    before = json.loads(RESULT.read_text())["groups"]
    seen = set(model["fit"])
    groups = {}
    ledger = []
    all_keys, all_counts, all_rows = [], {}, {}
    for role in ("calibration", "held", "second"):
        calibration = role == "calibration"
        keys, counts, rows = cohort("development" if calibration else role)
        if calibration:
            keys = model["calibration"]
        else:
            all_keys.extend(keys)
            all_counts.update(counts)
            all_rows.update(rows)
        if seen.intersection(keys):
            raise ValueError("Patient overlap")
        seen.update(keys)
        groups[role], deferred = audit(keys, counts, dataset(keys, rows), model, limit, cfg, calibration)
        ledger.extend((role, *event) for event in deferred)
    groups["pooled"], _ = audit(all_keys, all_counts, dataset(all_keys, all_rows), model, limit, cfg)
    for role, result in groups.items():
        for ms in ("100", "150"):
            if result[ms]["original"] != before[role][ms]["queue"]:
                raise ValueError("S review comparator drift")
        print(
            role,
            {
                k: [
                    v["flagged"],
                    v["flagged_fp"],
                    v["flagged_tp"],
                    v["unscored"],
                    v["patients_with_flagged_fp"],
                ]
                for k, v in result["100"].items()
            },
        )
    with LEDGER.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["sample", "patient", "peak_360hz", "score", "ref100", "ref150"])
        writer.writerows(ledger)
    files = [FROZEN, LEDGER, Path("scripts/s_context_report.py")]
    save(OUTPUT, dict(sources={p.as_posix(): digest(p) for p in files}, groups=groups))


if __name__ == "__main__":
    run()
