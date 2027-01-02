"""Audit S review workload against archived calls. This does not change predictions."""

from collections import Counter
import csv
import json
from pathlib import Path
import numpy as np
from scripts.s_review_train import MODEL, cohort, dataset, sources, split
from scripts.verify_assets import digest
from src.research import REPORT, save
from src.s_review import review

RESULT = REPORT / "s-review-results.json"


def bundle():
    model = json.loads(MODEL.read_text())
    if model["sources"] != sources():
        raise ValueError("Stale S review inputs")
    return model


def queue_limit(x, refs, scores):
    """Exploratory: prioritize 30% of stable, scored calibration false alarms for human review."""
    negative = (refs[:, 0] == refs[:, 1]) & ~np.isin(refs[:, 0], ["S", "Q"])
    target = int(np.ceil(0.30 * negative.sum()))
    valid = scores[negative & (x[:, 0] > 0)]
    if not 0 < target <= len(valid):
        raise ValueError("Insufficient calibration calls")
    return float(np.sort(valid)[target - 1])


def summarize(labels, owners, mask, support):
    correct = labels == "S"
    wrong = ~correct & (labels != "Q")
    found = Counter(owners[wrong & mask])
    lost = Counter(owners[correct & mask])
    return dict(
        references=int(support),
        tp=int(correct.sum()),
        fp=int(wrong.sum()),
        flagged=int(mask.sum()),
        flagged_fp=int((wrong & mask).sum()),
        flagged_tp=int((correct & mask).sum()),
        unscored=int(((labels == "Q") & mask).sum()),
        patients_with_flagged_fp=len(found),
        patients_with_flagged_tp=len(lost),
        fp_without_largest=sum(found.values()) - max(found.values(), default=0),
        flagged_by_reference=dict(sorted(Counter(labels[mask]).items())),
    )


def flagged(x, model, limit):
    scores, strict = review(x, model)
    return scores, strict, (x[:, 0] > 0) & (scores <= limit)


def audit(keys, counts, data, model, limit):
    x, refs, people, _ = data
    _, strict, queue = flagged(x, model, limit)
    masks = {"strict": strict, "queue": queue}
    result = dict(patients=len(keys), calls=len(x))
    for j, ms in enumerate(("100", "150")):
        support = sum(counts[k, ms][0] for k in keys)
        result[ms] = {name: summarize(refs[:, j], people, mask, support) for name, mask in masks.items()}
    return result


def npr_targets():
    with (REPORT / "npr-patients.csv").open() as stream:
        calls = [
            r
            for r in csv.DictReader(stream)
            if r["sample"] == "held" and r["arm"] == "verified" and r["class"] == "S"
        ]
    result = {}
    for ms in ("100", "150"):
        rows = [r for r in calls if r["tolerance_ms"] == ms]
        if len({r["patient"] for r in rows}) != 40 or len(rows) != 40:
            raise ValueError("Incomplete NPR table")
        absent = {r["patient"]: int(r["fp"]) for r in rows if int(r["references"]) == 0}
        result[ms] = dict(
            fp=sum(int(r["fp"]) for r in rows),
            no_s_patients=len(absent),
            no_s_fp=sum(absent.values()),
            targets=dict(Counter(absent).most_common(2)),
        )
    return result


def run():
    model = bundle()
    dev, counts, rows = cohort("development")
    fit, cal = split(dev)
    if fit != model["fit"] or cal != model["calibration"]:
        raise ValueError("Unexpected development split")
    data = dataset(cal, rows)
    limit = queue_limit(*data[:2], review(data[0], model)[0])
    groups = {"calibration": audit(cal, counts, data, model, limit)}
    seen = set(dev)
    combined, totals, events = [], {}, {}
    for role in ("held", "second"):
        keys, counts, rows = cohort(role)
        if seen.intersection(keys):
            raise ValueError("Patient overlap")
        seen.update(keys)
        groups[role] = audit(keys, counts, dataset(keys, rows), model, limit)
        combined.extend(keys)
        totals.update(counts)
        events.update(rows)
    pooled = dataset(combined, events)
    groups["pooled"] = audit(combined, totals, pooled, model, limit)
    x, refs, people, peaks = pooled
    scores, strict, queue = flagged(x, model, limit)
    ledger = REPORT / "s-review-queue.csv"
    with ledger.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["patient", "peak_360hz", "score", "ref100", "ref150", "strict", "queue"])
        for i in np.argsort(scores, kind="stable"):
            if strict[i] or queue[i]:
                writer.writerow(
                    [people[i], peaks[i], scores[i], *refs[i], int(strict[i]), int(queue[i])]
                )
    paths = [
        MODEL,
        ledger,
        Path("scripts/s_review_report.py"),
        REPORT / "npr-patients.csv",
        REPORT / "cld-second-events.csv",
        REPORT / "cld-second-patients.csv",
    ]
    save(
        RESULT,
        dict(
            sources={p.as_posix(): digest(p) for p in paths},
            queue_limit=limit,
            groups=groups,
            npr_baseline=npr_targets(),
        ),
    )
    print(groups["pooled"]["100"])


if __name__ == "__main__":
    run()
